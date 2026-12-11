use crate::movement::{HeldInput, KmBoxDriver, KmBoxPipe, MoveContext, RelativeMove, Smoothing};
use super::{check, fixture_frame, input, now_ms, AutomationController, Duration, Instant};
use serde_json::{json, Value};

#[derive(Default)]
struct MockKmBox {
    sent: Vec<RelativeMove>,
    disconnected: bool,
    live: bool,
    entries: Vec<(u8, bool)>,
    mask: u8,
    mask_axes: bool,
    takeover_requested: bool,
    delay_takeover_ack: bool,
    restore_ready: bool,
}

impl KmBoxDriver for MockKmBox {
    fn submit_relative(&mut self, command: RelativeMove, context: MoveContext) -> Result<(), &'static str> {
        if self.disconnected { return Err("Mock KMBox 发送失败"); }
        if self.live { assert_eq!(context.held.unwrap().mask, self.mask); }
        self.sent.push(command);
        Ok(())
    }

    fn start_live_many(&mut self, entries: &[(u8, bool)]) -> Result<(), &'static str> {
        if self.disconnected { return Err("Mock KMBox 未连接"); }
        self.live = true;
        self.entries = entries.to_vec();
        Ok(())
    }

    fn take_over(&mut self, held: HeldInput) -> Result<(), &'static str> {
        if !self.live || self.takeover_requested { return Err("Mock KMBox 未武装"); }
        self.mask_axes = self.entries.iter().find_map(|&(mask, axes)| (mask == held.mask).then_some(axes))
            .ok_or("Mock KMBox 未武装该热键")?;
        self.mask = held.mask;
        self.takeover_requested = true;
        Ok(())
    }

    fn axes_taken(&self) -> bool { self.live && self.takeover_requested && !self.delay_takeover_ack }

    fn can_arm_live(&self) -> bool { self.restore_ready }

    fn stop_live(&mut self) {
        self.live = false;
        self.entries.clear();
        self.mask = 0;
        self.mask_axes = false;
        self.takeover_requested = false;
    }
}

const FIRST: [[f64; 6]; 1] = [[320., 320., 360., 360., 0.8, 1.]];
const NEXT: [[f64; 6]; 1] = [[325., 328., 365., 368., 0.9, 1.]];

fn send_frame<D: KmBoxDriver>(gate: &mut AutomationController<D>, sequence: u64, boxes: &[[f64; 6]]) -> Option<Value> {
    gate.worker(&json!({"kind":"ndi_health","source":1,"frame_at":now_ms()}));
    gate.worker(&fixture_frame(sequence, boxes))
}

fn setup<D: KmBoxDriver>(driver: D) -> Result<AutomationController<D>, String> {
    let mut gate = AutomationController::with_driver(driver);
    gate.request_model(1);
    gate.request_stream(1);
    gate.worker(&json!({"kind":"model","model":1,"provider":"TensorRT"}));
    gate.worker(&json!({"kind":"stream_state","state":"live","source":1,"frame_at":now_ms()}));
    let profile = json!({
        "name":"模拟设备", "mask":3, "enabled_classes":[1,2], "priority":"confidence", "max_step":24,
        "switch_confirm_frames":2,
    });
    gate.configure(vec![serde_json::from_value(profile).map_err(|error| error.to_string())?])?;
    send_frame(&mut gate, 1, &FIRST);
    gate.buttons(&input(0, 0));
    gate.arm()?;
    Ok(gate)
}

fn verify_tracking() -> Result<(), String> {
    let mut gate = setup(MockKmBox::default())?;
    let start = gate.buttons(&input(3, 0)).ok_or("缺少首次锁定")?;
    check(start["candidate"]["lock_id"] == 1, "初次锁定编号错误")?;
    let original = [328., 327., 368., 367., 0.75, 1.];
    let challenger = [195., 262., 228., 303., 0.95, 2.];
    let other = [410., 350., 450., 395., 0.99, 2.];
    send_frame(&mut gate, 2, &[original, challenger]);
    check(gate.target_sample().is_some_and(|sample| sample.0 == 2), "新目标抢占了有效锁定")?;
    let lost = send_frame(&mut gate, 3, &[challenger]).ok_or("缺少丢失更新")?;
    check(lost["candidate"].is_null(), "丢失后留有位移")?;
    send_frame(&mut gate, 4, &[challenger]);
    check(gate.target_sample().is_none(), "只确认一帧就切换")?;
    let switched = send_frame(&mut gate, 5, &[other, challenger]).ok_or("未确认持续出现的新目标")?;
    check(switched["candidate"]["lock_id"] == 5 && switched["candidate"]["bounds"][0] == 195.0,
        "换锁编号或连续候选错误")?;
    Ok(())
}

fn verify_conversion() -> Result<(), String> {
    let mut smoothing = Smoothing::default();
    check(smoothing.relative([3.0, 4.0], [1.0, 1.0], 5.0, 10.0, 24, 1) == [0, 0], "径向死区错误")?;
    check(smoothing.relative([6.0, 10.0], [-0.5, 1.0], 5.0, 10.0, 24, 11) == [-3, 10], "校准方向或初始平滑错误")?;
    check(smoothing.relative([14.0, 20.0], [-0.5, 1.0], 5.0, 10.0, 24, 21) == [-5, 15], "半衰期平滑错误")?;
    check(smoothing.relative([-250.0, 5.0], [-0.5, 1.0], 0.0, 10.0, 24, 31) == [24, 10], "反向或硬限幅错误")?;
    check(smoothing.relative([0.0, 0.0], [1.0, 1.0], 5.0, 10.0, 24, 40) == [0, 0]
        && smoothing.relative([7.0, 0.0], [1.0, 1.0], 5.0, 10.0, 24, 41) == [7, 0], "死区残留了历史命令")?;
    Ok(())
}

#[cfg(all(test, not(feature = "kmbox-hold-diagnostics")))]
fn check_event_release(mask: u8, release: u8, hold_ms: u64) {
    let mut gate = setup(MockKmBox::default()).unwrap();
    let profile = json!({"mask":mask, "event_preview":true, "enabled_classes":[1]});
    gate.configure(vec![serde_json::from_value(profile).unwrap()]).unwrap();
    gate.arm().unwrap();
    let start = Instant::now();
    let mut press = input(mask, 0);
    press["link_at_ms"] = json!(now_ms());
    assert!(gate.buttons(&press).unwrap()["candidate"].is_object());
    let mut sequence = 2;
    let mut marked = false;
    loop {
        let age = start.elapsed().as_millis() as u64;
        let status = json!({"connected":true, "monitoring":true, "buttons":if age > 1200 { -1 } else { mask as i32 },
            "age_ms":age, "reports":1,"report_at_ms":now_ms()-age,"link_at_ms":now_ms()});
        gate.buttons(&status);
        if let Some(update) = send_frame(&mut gate, sequence, &FIRST) {
            marked |= update["event_hold_age_ms"].as_u64().is_some_and(|ms| ms >= 1200);
        }
        gate.tick();
        assert!(gate.target_sample().is_some());
        assert!(gate.movement.driver.sent.is_empty());
        if age >= hold_ms { break; }
        sequence += 1;
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(marked);
    let mut up = input(release, 0);
    up["link_at_ms"] = json!(now_ms());
    let update = gate.buttons(&up).unwrap();
    assert!(update["candidate"].is_null() && update["active"] == false);
    send_frame(&mut gate, sequence + 1, &FIRST);
    assert!(gate.target_sample().is_none());
}

#[test]
#[cfg(not(feature = "kmbox-hold-diagnostics"))]
fn right_release_after_6100_ms() { check_event_release(2, 0, 6100); }

#[test]
#[cfg(not(feature = "kmbox-hold-diagnostics"))]
fn chord_release_after_6200_ms() { check_event_release(3, 2, 6200); }

#[test]
#[cfg(not(feature = "kmbox-hold-diagnostics"))]
fn event_preview_auto_arms_without_mouse_reports_and_rearms_after_release() {
    let mut gate = AutomationController::with_driver(MockKmBox::default());
    let profile = json!({"mask":2, "event_preview":true, "enabled_classes":[1]});
    gate.configure(vec![serde_json::from_value(profile).unwrap()]).unwrap();
    gate.request_model(1);
    gate.request_stream(1);
    gate.worker(&json!({"kind":"model","model":1,"provider":"TensorRT"}));
    gate.worker(&json!({"kind":"stream_state","state":"live","source":1,"frame_at":now_ms()}));
    send_frame(&mut gate, 1, &FIRST);
    let mut status = json!({"connected":true,"monitoring":true,"buttons":-1,"age_ms":-1,"reports":0,"report_at_ms":0});
    assert!(gate.arm().is_err());
    status["link_at_ms"] = json!(now_ms());
    let ready = gate.buttons(&status).unwrap();
    assert_eq!(ready["state"], "Armed");
    assert!(ready["candidate"].is_null());

    let first_press = gate.buttons(&input(2, 0)).unwrap();
    assert!(first_press["candidate"].is_object());
    let first_release = gate.buttons(&input(0, 0)).unwrap();
    assert_eq!(first_release["state"], "Armed");
    assert!(first_release["candidate"].is_null());

    std::thread::sleep(Duration::from_millis(1250));
    status["link_at_ms"] = json!(now_ms());
    gate.buttons(&status);
    send_frame(&mut gate, 2, &FIRST);
    assert!(gate.tick().is_none());
    assert!(gate.buttons(&input(2, 0)).unwrap()["candidate"].is_object());
    assert!(gate.movement.driver.sent.is_empty());

    gate.disarm("手动停止 Dry Run");
    gate.buttons(&input(0, 0));
    gate.buttons(&input(2, 0));
    assert!(gate.target_sample().is_none());
    let profile = json!({"mask":2, "event_preview":true, "enabled_classes":[1]});
    let configured = gate.configure(vec![serde_json::from_value(profile).unwrap()]).unwrap();
    assert_eq!(configured["state"], "Ready");
}

#[cfg(test)]
fn physical_input(mask: u8, report: u64) -> Value {
    let stamp = now_ms();
    let mut event = input(mask, 0);
    event["reports"] = json!(report);
    event["report_at_ms"] = json!(stamp);
    event["link_at_ms"] = json!(stamp);
    event
}

#[test]
#[cfg(feature = "kmbox-hold-diagnostics")]
fn diagnostics_rejects_heartbeat_and_requires_manual_rearm() {
    let mut gate = setup(MockKmBox::default()).unwrap();
    let profile = json!({"mask":3,"enabled_classes":[1],"event_preview":true});
    gate.configure(vec![serde_json::from_value(profile).unwrap()]).unwrap();
    gate.buttons(&physical_input(0, 1));
    assert!(gate.arm().is_ok());
    gate.buttons(&physical_input(3, 2));
    assert!(gate.target_sample().is_some());
    let status = json!({"connected":true,"monitoring":true,"buttons":-1,"age_ms":1201,
        "reports":2,"link_at_ms":now_ms(),"heartbeat_acks":2});
    let locked = gate.buttons(&status).unwrap();
    assert_eq!(locked["last_stop"]["reason"], "KMBox 物理按键报文已过期");
    assert_eq!(locked["last_stop"]["cleared_pending"], true);
    assert!(locked["candidate"].is_null());

    gate.buttons(&physical_input(0, 3));
    gate.buttons(&physical_input(3, 4));
    send_frame(&mut gate, 2, &NEXT);
    gate.tick();
    assert!(gate.target_sample().is_none());
    assert!(gate.movement.driver.sent.is_empty());
    gate.buttons(&physical_input(0, 5));
    assert!(gate.arm().is_ok());
    assert!(gate.buttons(&physical_input(3, 6)).unwrap()["candidate"].is_object());
    let network = gate.buttons(&json!({"connected":false,"monitoring":false})).unwrap();
    assert_eq!(network["last_stop"]["reason"], "KMBox 监控已断开或停止");
    assert!(network["candidate"].is_null());
    gate.monitor_changed();
    gate.buttons(&physical_input(0, 1));
    gate.buttons(&physical_input(3, 2));
    send_frame(&mut gate, 3, &NEXT);
    assert!(gate.target_sample().is_none());
    assert!(gate.movement.driver.sent.is_empty());
}

#[cfg(test)]
fn real_gate(mask: u8, classes: Value) -> AutomationController<MockKmBox> {
    real_gate_with(mask, classes, 120, true, 2, false)
}

#[cfg(test)]
fn real_gate_with(mask: u8, classes: Value, max_speed: u16, mask_axes: bool, switch_confirm: u8,
    use_crosshair_check: bool) -> AutomationController<MockKmBox> {
    let mut profile = real_profile(1, "单方案", mask, max_speed, mask_axes);
    profile["classes"] = classes;
    profile["switch_confirm_frames"] = json!(switch_confirm);
    profile["use_crosshair_check"] = json!(use_crosshair_check);
    real_gate_for(vec![profile])
}

#[cfg(test)]
fn real_profile(id: u32, name: &str, mask: u8, speed: u16, mask_axes: bool) -> Value {
    json!({"id":id,"name":name,"mask":mask,"enabled_classes":[1,2],"event_preview":true,
        "max_speed":speed,"acceleration":4000,"mask_axes":mask_axes,"switch_confirm_frames":1,
        "range_percent":100.0,
        "calibration_site":{"source":"test-source","device":"1234ABCD","desktop":[2560,1440],"crop":[640,640],"observed":[10,10]}})
}

#[cfg(test)]
fn real_gate_for(profiles: Vec<Value>) -> AutomationController<MockKmBox> {
    let mut gate = setup(MockKmBox::default()).unwrap();
    gate.request_device("1234ABCD");
    gate.request_named_stream(1, "test-source".into());
    gate.worker(&json!({"kind":"stream_state","state":"live","source":1,"frame_at":now_ms()}));
    gate.configure(profiles.into_iter().map(|profile| serde_json::from_value(profile).unwrap()).collect()).unwrap();
    gate
}

#[cfg(test)]
fn setup_real() -> AutomationController<MockKmBox> {
    let mut gate = real_gate(3, json!([1]));
    send_frame(&mut gate, 1, &FIRST);
    assert!(gate.arm_real().is_err());
    gate.buttons(&physical_input(0, 1));
    assert_eq!(gate.arm_real().unwrap()["mode"], "real");
    assert!(gate.movement.driver.live);
    gate
}

#[test]
fn real_tracking_requires_valid_profile_and_allows_custom_hotkeys_and_classes() {
    let mut no_classes = real_gate(3, json!([]));
    send_frame(&mut no_classes, 1, &FIRST);
    no_classes.buttons(&physical_input(0, 1));
    assert!(no_classes.arm_real().unwrap_err().contains("识别类别"));
    let mut custom = real_gate_with(2, json!([1, 2]), 480, false, 1, false);
    send_frame(&mut custom, 1, &FIRST);
    custom.buttons(&physical_input(0, 1));
    assert_eq!(custom.arm_real().unwrap()["mode"], "real");
    assert_eq!(custom.movement.driver.entries, vec![(2, false)]);
    custom.buttons(&physical_input(2, 2));
    assert_eq!(custom.movement.driver.mask, 2);
    assert!(!custom.movement.driver.mask_axes);
}

#[test]
fn real_standby_switches_profiles_without_interrupting_an_active_hold() {
    let mut right = real_profile(1, "右键方案", 2, 120, true);
    right["reference_x"] = json!(37.5);
    right["use_crosshair_check"] = json!(true);
    let mut side = real_profile(2, "侧键方案", 8, 480, false);
    side["reference_x"] = json!(65.0);
    let mut gate = real_gate_for(vec![right, side]);
    gate.configure_crosshair(&mut crosshair_config(true, 0, "dynamic"));
    send_frame(&mut gate, 1, &FIRST);
    gate.buttons(&physical_input(1, 1)); // Left is unrelated to either standby profile.
    let armed = gate.arm_real().unwrap();
    assert_eq!(armed["real_armed_profiles"], json!([1, 2]));
    assert!(armed["crosshair_profile_id"].is_null());
    assert_eq!(gate.movement.driver.entries, vec![(2, true), (8, false)]);

    let right = gate.buttons(&physical_input(3, 2)).unwrap();
    assert_eq!(right["profile_id"], 1);
    assert_eq!(right["crosshair_profile_id"], 1);
    assert!(right["candidate"].is_null());
    assert!(gate.movement.driver.mask_axes);
    assert_eq!(gate.movement.driver.mask, 2);
    send_frame(&mut gate, 2, &FIRST);
    assert_eq!(gate.snapshot()["crosshair_paused"], true);
    let mut config = crosshair_config(true, 0, "dynamic");
    let (revision, _) = gate.configure_crosshair(&mut config);
    assert_eq!(json!(config)["center_pct"], json!([37.5, 50.0]));
    for sequence in 3..=6 {
        crosshair_frame(&mut gate, sequence, revision, true, Some([244.0, 320.0]));
        gate.tick();
        std::thread::sleep(Duration::from_millis(18));
    }
    let count = gate.movement.driver.sent.len();
    assert!(count > 0);
    assert!(gate.movement.driver.sent.iter().all(|movement|
        f64::from(movement.dx).hypot(f64::from(movement.dy)) <= 2.04));
    assert_eq!(gate.snapshot()["candidate"]["reference"], json!([244.0, 320.0]));

    assert!(gate.buttons(&physical_input(2, 3)).is_none());
    assert!(gate.buttons(&physical_input(11, 4)).is_none()); // Left and another standby key cannot preempt right.
    assert!(gate.buttons(&physical_input(3, 5)).is_none());
    assert_eq!(gate.snapshot()["state"], "Running");
    assert_eq!(gate.movement.driver.mask, 2);
    let released = gate.buttons(&physical_input(1, 6)).unwrap();
    assert_eq!(released["state"], "Stopped");
    assert_eq!(released["real_armed_profiles"], json!([1, 2]));
    assert!(released["crosshair_profile_id"].is_null());
    assert!(gate.tick().is_none());
    gate.movement.driver.restore_ready = true;
    assert_eq!(gate.tick().unwrap()["state"], "Armed");

    let side = gate.buttons(&physical_input(9, 7)).unwrap();
    assert_eq!(side["profile_id"], 2);
    assert_eq!(side["crosshair_profile_id"], 2);
    assert!(!gate.movement.driver.mask_axes);
    assert_eq!(gate.movement.driver.mask, 8);
    let far = [[490., 300., 530., 340., 0.9, 1.]];
    for sequence in 7..=11 {
        send_frame(&mut gate, sequence, &far);
        gate.tick();
        std::thread::sleep(Duration::from_millis(18));
    }
    assert_eq!(gate.snapshot()["candidate"]["reference"], json!([416.0, 320.0]));
    assert_eq!(gate.snapshot()["crosshair_paused"], false);
    assert!(gate.movement.driver.sent[count..].iter().any(|movement| movement.dx > 2));
    gate.buttons(&physical_input(1, 8));
    assert_eq!(gate.tick().unwrap()["state"], "Armed");
}

#[test]
fn real_standby_prioritizes_chords_and_waits_for_the_entire_group_to_release() {
    let mut gate = real_gate_for(vec![
        real_profile(1, "右键", 2, 120, true),
        real_profile(2, "组合键", 3, 120, true),
        real_profile(3, "侧键", 8, 120, false),
    ]);
    send_frame(&mut gate, 1, &FIRST);
    gate.buttons(&physical_input(0, 1));
    assert!(gate.arm_real().is_ok());
    assert_eq!(gate.buttons(&physical_input(3, 2)).unwrap()["profile_id"], 2);
    let stopped = gate.buttons(&physical_input(2, 3)).unwrap();
    assert_eq!(stopped["state"], "Stopped");
    assert!(!gate.movement.driver.takeover_requested);
    gate.movement.driver.restore_ready = true;
    assert_eq!(gate.tick().unwrap()["state"], "Stopped");
    send_frame(&mut gate, 2, &FIRST);
    assert!(gate.tick().is_none());
    assert!(!gate.movement.driver.live);
    gate.buttons(&physical_input(0, 4));
    let armed = gate.tick().unwrap();
    assert_eq!(armed["state"], "Armed");
    assert_eq!(armed["real_armed_profiles"], json!([1, 2, 3]));
    assert_eq!(gate.buttons(&physical_input(10, 5)).unwrap()["profile_id"], 1); // Equal width: list order wins.
}

#[test]
fn real_standby_validates_each_hold_and_excludes_toggle_profiles() {
    for (field, value, problem) in [
        ("calibration_site", Value::Null, "校准"),
        ("classes", json!([]), "识别类别"),
    ] {
        let ready = real_profile(1, "右键", 2, 120, true);
        let mut invalid = real_profile(2, "缺项侧键", 8, 480, false);
        invalid[field] = value;
        let mut gate = real_gate_for(vec![ready.clone(), invalid.clone()]);
        send_frame(&mut gate, 1, &FIRST);
        gate.buttons(&physical_input(0, 1));
        let error = gate.arm_real().unwrap_err();
        assert!(error.contains("缺项侧键") && error.contains(problem), "{error}");
        assert!(gate.movement.driver.entries.is_empty());

        invalid["toggle"] = json!(true);
        let mut gate = real_gate_for(vec![ready, invalid]);
        send_frame(&mut gate, 1, &FIRST);
        gate.buttons(&physical_input(8, 1));
        assert_eq!(gate.arm_real().unwrap()["real_armed_profiles"], json!([1]));
        assert_eq!(gate.movement.driver.entries, vec![(2, true)]);
    }
}

#[test]
fn unloading_the_model_stops_control_and_allows_rearming() {
    for real in [false, true] {
        let mut gate = if real { setup_real() } else { setup(MockKmBox::default()).unwrap() };
        gate.buttons(&physical_input(3, 2));
        send_frame(&mut gate, 2, &FIRST);
        assert_eq!(gate.snapshot()["state"], "Running");
        assert_eq!(gate.movement.driver.takeover_requested, real);

        assert_eq!(gate.unload_model(2)["state"], "Stopped");
        assert!(!gate.movement.driver.live);
        assert!(!gate.movement.driver.takeover_requested);
        assert!(!gate.movement.has_pending());
        assert!(gate.snapshot()["observation"]["inference_age_ms"].is_null());
        gate.worker(&json!({"kind":"model","model":2,"unloaded":true}));
        gate.worker(&json!({"kind":"model","model":1,"provider":"TensorRT"}));
        assert_eq!(gate.snapshot()["state"], "Stopped");
        assert!(gate.arm().is_err());

        gate.request_model(3);
        gate.worker(&json!({"kind":"model","model":3,"provider":"TensorRT"}));
        let mut frame = fixture_frame(3, &FIRST);
        frame["model"] = json!(3);
        gate.worker(&frame);
        gate.buttons(&physical_input(0, 3));
        let update = if real { gate.arm_real() } else { gate.arm() };
        assert_eq!(update.unwrap()["state"], "Armed");
    }
}

#[test]
fn unloaded_acknowledgement_keeps_idle_controller_out_of_fault() {
    let mut gate = setup(MockKmBox::default()).unwrap();
    gate.stop_manual();
    assert_eq!(gate.unload_model(2)["state"], "Idle");
    gate.worker(&json!({"kind":"model","model":2,"unloaded":true}));
    assert_eq!(gate.snapshot()["state"], "Idle");
    assert_eq!(gate.snapshot()["reason"], "等待模型就绪");
}

#[test]
fn real_tracking_waits_for_mask_ack_and_releases_before_late_ack() {
    let mut gate = setup_real();
    gate.movement.driver.delay_takeover_ack = true;
    assert!(!gate.movement.driver.takeover_requested);
    gate.buttons(&physical_input(3, 2));
    assert!(gate.movement.driver.takeover_requested);
    send_frame(&mut gate, 2, &[]);
    assert_eq!(gate.snapshot()["state"], "Armed");
    send_frame(&mut gate, 3, &FIRST);
    assert!(gate.target_sample().is_some());
    assert!(!gate.movement.has_pending());
    gate.tick();
    assert!(gate.movement.driver.sent.is_empty());
    gate.buttons(&physical_input(0, 3));
    gate.movement.driver.delay_takeover_ack = false;
    send_frame(&mut gate, 4, &FIRST);
    gate.tick();
    assert!(!gate.movement.driver.takeover_requested);
    assert!(gate.movement.driver.sent.is_empty());
}

#[test]
fn real_tracking_requires_both_keys_and_fresh_frames() {
    let mut gate = setup_real();
    gate.buttons(&physical_input(2, 2));
    send_frame(&mut gate, 2, &FIRST);
    assert!(gate.target_sample().is_none());
    gate.buttons(&physical_input(1, 3));
    assert!(!gate.movement.driver.takeover_requested);
    gate.buttons(&physical_input(3, 4));
    assert!(gate.target_sample().is_none());
    for sequence in 3..9 {
        send_frame(&mut gate, sequence, &FIRST);
        gate.tick();
        std::thread::sleep(Duration::from_millis(18));
    }
    let sent = gate.movement.driver.sent.len();
    assert!(sent > 0);
    assert!(gate.movement.driver.sent.iter().all(|m| f64::from(m.dx).hypot(f64::from(m.dy)) <= 2.04));
    gate.tick();
    assert_eq!(gate.movement.driver.sent.len(), sent);
    send_frame(&mut gate, 9, &FIRST);
    assert!(gate.movement.driver.live);
    let released = gate.buttons(&physical_input(2, 5)).unwrap();
    assert_eq!(released["state"], "Stopped");
    gate.buttons(&physical_input(3, 6));
    gate.tick();
    assert!(!gate.movement.driver.live);
    assert_eq!(gate.movement.driver.sent.len(), sent);
}

#[test]
fn waiting_for_chord_tolerates_idle_silence_without_sending() {
    let mut gate = setup_real();
    gate.buttons(&input(0, 1201));
    assert_eq!(gate.snapshot()["state"], "Armed");
    assert!(!gate.movement.driver.takeover_requested);
    gate.buttons(&physical_input(3, 2));
    assert!(gate.movement.driver.takeover_requested);
}

#[test]
fn clean_release_waits_for_restore_ack_and_all_buttons_up_before_rearming() {
    let mut gate = setup_real();
    gate.buttons(&physical_input(3, 2));
    send_frame(&mut gate, 2, &FIRST);
    assert!(gate.movement.has_pending());
    gate.buttons(&physical_input(1, 3));
    assert!(!gate.movement.has_pending() && !gate.movement.driver.live);
    assert!(gate.tick().is_none());
    gate.buttons(&physical_input(3, 4));
    gate.movement.driver.restore_ready = true;
    assert_eq!(gate.tick().unwrap()["state"], "Stopped");
    assert!(gate.tick().is_none());
    gate.buttons(&physical_input(0, 5));
    assert_eq!(gate.tick().unwrap()["state"], "Armed");
    assert!(!gate.movement.driver.takeover_requested);
    gate.buttons(&physical_input(3, 6));
    assert!(gate.movement.driver.takeover_requested);
    gate.buttons(&physical_input(0, 7));
    gate.stop_manual();
    gate.tick();
    assert!(!gate.movement.driver.live);
}

#[test]
fn stale_326ms_frame_clears_real_queue_and_cannot_rearm() {
    let mut gate = setup_real();
    gate.buttons(&physical_input(3, 2));
    send_frame(&mut gate, 2, &FIRST);
    assert!(gate.movement.has_pending());

    std::thread::sleep(Duration::from_millis(326));
    let mut stale = fixture_frame(4, &NEXT);
    stale["frame_at"] = json!(now_ms() - 326);
    assert!(gate.worker(&stale).is_none());
    let stopped = gate.tick().unwrap();
    let stop = &stopped["last_stop"];
    assert_eq!(stop["mode"], "real");
    assert_eq!(stop["reason"], "NDI 最新帧超时");
    assert_eq!(stop["age_limit_ms"], 150);
    assert_eq!(stop["frame_sequence"], 2);
    assert!(stop["video_age_ms"].as_u64().unwrap() >= 326);
    assert_eq!(stop["video_age_ms"].as_u64().unwrap(),
        stop["at_ms"].as_u64().unwrap() - stop["video_frame_at_ms"].as_u64().unwrap());
    assert_eq!(stop["cleared_pending"], true);
    assert!(stopped["candidate"].is_null() && !gate.movement.has_pending());

    let sdk = gate.worker(&json!({"kind":"stream_state","state":"lost","source":1})).unwrap();
    assert_eq!(&sdk["last_stop"], stop);
    gate.worker(&json!({"kind":"stream_state","state":"resumed","source":1,"frame_at":now_ms()}));
    gate.buttons(&physical_input(3, 3));
    send_frame(&mut gate, 5, &FIRST);
    gate.tick();
    assert!(gate.movement.driver.sent.is_empty() && !gate.movement.driver.live);
    assert!(gate.arm_real().is_err());
    gate.buttons(&physical_input(0, 4));
    assert!(gate.arm_real().is_ok());
}

#[test]
#[cfg(not(feature = "kmbox-hold-diagnostics"))]
fn real_tracking_holds_stationary_while_link_is_alive_and_faults_on_link_loss() {
    let mut gate = setup_real();
    gate.buttons(&physical_input(3, 2));
    send_frame(&mut gate, 2, &FIRST);
    assert!(gate.target_sample().is_some());
    let mut stationary = input(3, 1500);
    stationary["link_at_ms"] = json!(now_ms());
    gate.expire_report_for_test();
    assert!(gate.buttons(&stationary).is_none());
    assert!(gate.tick().is_none());
    assert_eq!(gate.snapshot()["state"], "Running");
    assert_eq!(gate.snapshot()["observation"]["button_mask"], 3);
    std::thread::sleep(Duration::from_millis(18));
    send_frame(&mut gate, 3, &FIRST);
    assert!(gate.tick().is_none());
    assert!(!gate.movement.driver.sent.is_empty());

    gate.buttons(&physical_input(2, 3));
    assert_eq!(gate.snapshot()["state"], "Stopped");
    gate.movement.driver.restore_ready = true;
    gate.buttons(&physical_input(0, 4));
    assert_eq!(gate.tick().unwrap()["state"], "Armed");

    gate.buttons(&physical_input(3, 5));
    send_frame(&mut gate, 4, &FIRST);
    gate.buttons(&stationary);
    gate.expire_link_for_test();
    assert_eq!(gate.tick().unwrap()["state"], "Fault");
}

#[test]
fn real_tracking_stands_by_without_target_and_resumes_across_losses_and_uncapped_speed() {
    let mut gate = real_gate_with(8, json!([1, 2]), 480, false, 1, false);
    send_frame(&mut gate, 1, &FIRST);
    gate.buttons(&physical_input(0, 1));
    assert_eq!(gate.arm_real().unwrap()["mode"], "real");
    gate.buttons(&physical_input(8, 2));
    assert!(gate.movement.driver.takeover_requested);
    let standby = send_frame(&mut gate, 2, &[]).unwrap();
    assert_eq!(standby["state"], "Armed");
    assert!(standby["armed"] == true && standby["candidate"].is_null());

    // Target at x=500 is 180px from center (beyond old 64px cap) and ramps past 120 units/s.
    let far = [[480., 300., 520., 340., 0.9, 2.]];
    let locked = send_frame(&mut gate, 3, &far).unwrap();
    assert_eq!(locked["state"], "Running");
    assert!(locked["candidate"]["range_px"].as_f64().unwrap() > 64.0);
    gate.tick();
    for seq in 4..=6 {
        std::thread::sleep(Duration::from_millis(18));
        send_frame(&mut gate, seq, &far);
        gate.tick();
    }
    assert!(gate.movement.driver.sent.iter().any(|m| m.dx > 2));

    let lost = send_frame(&mut gate, 7, &[]).unwrap();
    assert_eq!(lost["state"], "Armed");
    assert!(lost["candidate"].is_null() && !gate.movement.has_pending());

    // Unrelated left click while side button stays held does not interrupt or block reacquisition.
    gate.buttons(&physical_input(9, 3));
    std::thread::sleep(Duration::from_millis(18));
    let before = gate.movement.driver.sent.len();
    let resumed = send_frame(&mut gate, 8, &FIRST).unwrap();
    assert_eq!(resumed["state"], "Running");
    gate.tick();
    assert!(gate.movement.driver.sent.len() > before);

    // Releasing side button while left button remains pressed stops and re-arms.
    gate.movement.driver.restore_ready = true;
    let released = gate.buttons(&physical_input(1, 4)).unwrap();
    assert_eq!(released["state"], "Stopped");
    assert_eq!(gate.tick().unwrap()["state"], "Armed");
}

#[cfg(test)]
fn crosshair_config(enabled: bool, grace: u8, mode: &str) -> crate::control::CrosshairConfig {
    serde_json::from_value(json!({"enabled":enabled,"center_pct":[50,50],"radius_px":35,"min_pixels":4,
        "mode":mode,"max_offset_px":12,"grace_frames":grace,"colors":[[255,255,255,45]]})).unwrap()
}

#[cfg(test)]
fn start_crosshair_gate(use_check: bool, enabled: bool, grace: u8, mode: &str)
    -> (AutomationController<MockKmBox>, u64)
{
    let mut gate = real_gate_with(3, json!([1]), 120, true, 1, use_check);
    let (revision, _) = gate.configure_crosshair(&mut crosshair_config(enabled, grace, mode));
    send_frame(&mut gate, 1, &FIRST);
    gate.buttons(&physical_input(0, 1));
    let armed = gate.arm_real().unwrap();
    assert!(armed["profile_id"].is_null());
    assert!(armed["crosshair_profile_id"].is_null());
    assert_eq!(armed["real_armed_profiles"], json!([1]));
    gate.buttons(&physical_input(3, 2));
    (gate, revision)
}

#[cfg(test)]
fn crosshair_frame(gate: &mut AutomationController<MockKmBox>, sequence: u64, revision: u64,
    found: bool, center: Option<[f64; 2]>)
{
    gate.worker(&json!({"kind":"ndi_health","source":1,"frame_at":now_ms()}));
    let mut frame = fixture_frame(sequence, &FIRST);
    frame["crosshair"] = json!({"revision":revision,"found":found,"pixels":if found { 4 } else { 0 },"center":center});
    gate.worker(&frame);
}

#[test]
fn crosshair_gate_requires_both_switches() {
    for (use_check, enabled) in [(false, true), (true, false)] {
        let (mut gate, _) = start_crosshair_gate(use_check, enabled, 0, "gate");
        send_frame(&mut gate, 2, &FIRST);
        assert_eq!(gate.snapshot()["state"], "Running");
        assert!(gate.movement.has_pending());
    }
}

#[test]
fn crosshair_uses_each_active_dry_run_profiles_reference() {
    let mut gate = setup(MockKmBox::default()).unwrap();
    let profiles = [(1, 1, 40.0), (2, 2, 65.0)].map(|(id, mask, reference_x)| {
        serde_json::from_value(json!({"id":id,"mask":mask,"reference_x":reference_x,
            "enabled_classes":[1],"use_crosshair_check":true})).unwrap()
    });
    gate.configure(Vec::from(profiles)).unwrap();
    let mut editor_config = crosshair_config(true, 0, "gate");
    gate.configure_crosshair(&mut editor_config);
    send_frame(&mut gate, 1, &FIRST);
    gate.buttons(&physical_input(0, 1));
    assert!(gate.arm().unwrap()["crosshair_profile_id"].is_null());

    for (id, mask, reference_x, report) in [(1, 1, 40.0, 2), (2, 2, 65.0, 3)] {
        let activated = gate.buttons(&physical_input(mask, report)).unwrap();
        assert_eq!(activated["crosshair_profile_id"], id);
        assert_eq!(activated["crosshair_paused"], true);
        assert!(activated["crosshair_found"].is_null());

        let mut editor_config = crosshair_config(true, 0, "gate");
        let (revision, _) = gate.configure_crosshair(&mut editor_config);
        assert_eq!(json!(editor_config)["center_pct"], json!([reference_x, 50.0]));
        crosshair_frame(&mut gate, report, revision, true, None);
        assert_eq!(gate.snapshot()["candidate"]["reference"], json!([reference_x * 6.4, 320.0]));

        let (same_revision, update) = gate.configure_crosshair(&mut crosshair_config(true, 0, "gate"));
        assert_eq!(same_revision, revision);
        assert_eq!(update["state"], "Running");
        assert_eq!(update["crosshair_paused"], false);
    }
}

#[test]
fn crosshair_gate_pauses_after_grace_recovers_and_stops_on_release() {
    let (mut gate, revision) = start_crosshair_gate(true, true, 1, "gate");
    crosshair_frame(&mut gate, 2, revision, true, None);
    assert!(gate.movement.has_pending());
    crosshair_frame(&mut gate, 3, revision, false, None);
    assert_eq!(gate.snapshot()["state"], "Running");
    crosshair_frame(&mut gate, 3, revision, false, None);
    assert_eq!(gate.snapshot()["state"], "Running");
    crosshair_frame(&mut gate, 4, revision, false, None);
    let paused = gate.snapshot();
    assert_eq!(paused["state"], "Armed");
    assert_eq!(paused["crosshair_paused"], true);
    assert_eq!(paused["crosshair_found"], false);
    assert_eq!(paused["crosshair_pixels"], 0);
    assert!(paused["candidate"].is_null() && !gate.movement.has_pending());
    assert!(gate.movement.driver.axes_taken());
    gate.tick();
    assert!(gate.movement.driver.sent.is_empty());

    crosshair_frame(&mut gate, 5, revision, true, None);
    assert_eq!(gate.snapshot()["state"], "Running");
    assert!(gate.movement.has_pending());
    gate.tick();
    assert!(!gate.movement.driver.sent.is_empty());

    send_frame(&mut gate, 6, &FIRST);
    assert_eq!(gate.snapshot()["crosshair_paused"], true);
    assert!(gate.movement.driver.axes_taken());
    gate.buttons(&physical_input(2, 3));
    let stopped = gate.snapshot();
    assert_eq!(stopped["state"], "Stopped");
    assert!(stopped["crosshair_profile_id"].is_null());
    assert_eq!(stopped["real_armed_profiles"], json!([1]));
    assert!(!gate.movement.driver.axes_taken() && !gate.movement.has_pending());
}

#[test]
fn crosshair_pause_keeps_disconnection_protections_active() {
    for event in [
        json!({"kind":"stream_state","source":1,"state":"lost"}),
        json!({"connected":false,"monitoring":false}),
    ] {
        let (mut gate, _) = start_crosshair_gate(true, true, 0, "gate");
        send_frame(&mut gate, 2, &FIRST);
        assert_eq!(gate.snapshot()["crosshair_paused"], true);
        let update = if event["kind"] == "stream_state" { gate.worker(&event) } else { gate.buttons(&event) };
        let stopped = update.unwrap();
        assert_eq!(stopped["state"], "Fault");
        assert_eq!(stopped["crosshair_paused"], false);
        assert!(stopped["candidate"].is_null() && !gate.movement.driver.axes_taken());
    }
}

#[test]
fn crosshair_rejects_stale_settings_and_limits_dynamic_reference() {
    let (mut gate, old_revision) = start_crosshair_gate(true, true, 2, "gate");
    crosshair_frame(&mut gate, 2, old_revision, true, Some([340.0, 320.0]));
    assert_eq!(gate.snapshot()["candidate"]["reference"], json!([320.0, 320.0]));

    let (revision, update) = gate.configure_crosshair(&mut crosshair_config(true, 2, "dynamic"));
    assert_eq!(update["crosshair_paused"], true);
    assert!(!gate.movement.has_pending());
    crosshair_frame(&mut gate, 3, old_revision, true, Some([340.0, 320.0]));
    assert_eq!(gate.snapshot()["crosshair_paused"], true);
    crosshair_frame(&mut gate, 4, revision, true, Some([340.0, 320.0]));
    assert_eq!(gate.snapshot()["candidate"]["reference"], json!([332.0, 320.0]));
    crosshair_frame(&mut gate, 5, revision, true, Some([324.0, 325.0]));
    assert_eq!(gate.snapshot()["candidate"]["reference"], json!([324.0, 325.0]));
    crosshair_frame(&mut gate, 6, revision, true, Some([900.0, 320.0]));
    assert_eq!(gate.snapshot()["candidate"]["reference"], json!([320.0, 320.0]));
}

#[test]
fn real_tracking_faults_clear_candidates_and_require_new_arm() {
    for fault in ["network", "frame", "input", "model", "ack", "stop", "release_left", "release_right"] {
        let mut gate = setup_real();
        gate.buttons(&physical_input(3, 2));
        send_frame(&mut gate, 2, &FIRST);
        assert!(gate.target_sample().is_some());
        let update = match fault {
            "network" => gate.buttons(&json!({"connected":false,"monitoring":false})).unwrap(),
            "frame" => gate.worker(&json!({"kind":"stream_state","state":"lost","source":1})).unwrap(),
            "input" => {
                gate.expire_link_for_test();
                gate.buttons(&input(3, 1201)).unwrap()
            }
            "model" => gate.worker(&json!({"kind":"model","model":1,"error":"fault"})).unwrap(),
            "ack" => gate.live_fault("KMBox 命令应答超时").unwrap(),
            "stop" => gate.stop_manual(),
            "release_left" => gate.buttons(&physical_input(2, 3)).unwrap(),
            "release_right" => gate.buttons(&physical_input(1, 3)).unwrap(),
            _ => unreachable!(),
        };
        assert!(update["candidate"].is_null() && update["armed"] == false, "{fault}");
        assert!(update["last_stop"]["cleared_pending"] == true, "{fault}");
        if fault == "stop" { assert_eq!(update["last_stop"]["reason"], "已停止跟随，请按需重新启用"); }
        assert!(!gate.movement.driver.live, "{fault}");
        if !fault.starts_with("release_") { gate.movement.driver.restore_ready = true; }
        gate.buttons(&physical_input(3, 4));
        gate.buttons(&physical_input(0, 5));
        gate.tick();
        assert!(gate.target_sample().is_none() && gate.movement.driver.sent.is_empty(), "{fault}");
    }
}

pub(super) fn verify() -> Result<Value, String> {
    verify_conversion()?;
    verify_tracking()?;

    let mut calibrated = setup(MockKmBox::default())?;
    let measurement = serde_json::to_value(crate::calibration::estimate(13.0, 13.0)?)
        .map_err(|error| error.to_string())?;
    calibrated.configure(vec![serde_json::from_value(json!({
        "name":"实测校准复核", "mask":3, "enabled_classes":[6],
        "gain_x":measurement["gain_x"], "gain_y":measurement["gain_y"],
        "invert_x":measurement["invert_x"], "invert_y":measurement["invert_y"],
    })).map_err(|error| error.to_string())?])?;
    send_frame(&mut calibrated, 2, &[[287.3, 321.8, 307.3, 341.8, 0.966, 6.0]]);
    calibrated.arm()?;
    let target = calibrated.buttons(&input(3, 0)).ok_or("现场坐标复核未生成候选")?;
    check(target["candidate"]["relative"] == json!([-17,9]) && target["candidate"]["signed_scale"] == json!([10.0/13.0,10.0/13.0]),
        "现场坐标的校准换算或比例记录错误")?;

    let mut gate = setup(MockKmBox::default())?;
    for (single, other) in [(1, 2), (2, 1)] {
        gate.buttons(&input(single, 0));
        gate.tick();
        check(gate.movement.driver.sent.is_empty(), "单键错误调度")?;
        gate.buttons(&input(3, 0));
        gate.buttons(&input(other, 0));
        gate.tick();
        check(gate.movement.driver.sent.is_empty(), "释放后仍发送已排队位移")?;
        gate.buttons(&input(0, 0));
    }
    gate.buttons(&input(3, 0));
    send_frame(&mut gate, 2, &NEXT);
    let at = Instant::now();
    gate.tick_at(at);
    gate.tick_at(at + Duration::from_millis(4));
    check(gate.movement.driver.sent.as_slice() == [RelativeMove { dx: 24, dy: 24 }], "新命令未覆盖旧命令或发生重复提交")?;
    send_frame(&mut gate, 3, &FIRST);
    gate.tick_at(at + Duration::from_millis(8));
    check(gate.movement.submitted == 1, "超出调度频率")?;
    gate.tick_at(at + Duration::from_millis(20));
    check(gate.movement.driver.sent.last() == Some(&RelativeMove { dx: 20, dy: 20 }) && gate.movement.submitted == 2,
        "调度未消费限速期间的最新命令")?;
    send_frame(&mut gate, 4, &NEXT);
    gate.tick_at(Instant::now() + Duration::from_millis(46));
    check(gate.movement.submitted == 2 && gate.movement.expired == 1, "过期命令未丢弃")?;
    send_frame(&mut gate, 5, &NEXT);
    send_frame(&mut gate, 6, &[]);
    gate.tick_at(Instant::now() + Duration::from_millis(40));
    check(gate.movement.submitted == 2, "目标消失后仍提交")?;

    for event in ["network", "stale_buttons", "stale_video", "model", "emergency", "send_failure"] {
        let mut gate = setup(MockKmBox::default())?;
        gate.buttons(&input(3, 0));
        let fault = match event {
            "network" => gate.buttons(&json!({"connected":false,"monitoring":false})),
            "stale_buttons" => gate.buttons(&input(3, 1201)),
            "stale_video" => {
                gate.worker(&json!({"kind":"stream_state","state":"live","source":1,"frame_at":now_ms()-151}));
                gate.tick()
            }
            "model" => gate.worker(&json!({"kind":"model","model":1,"error":"mock"})),
            "emergency" => Some(gate.disarm("mock emergency stop")),
            _ => { gate.movement.driver.disconnected = true; gate.tick() }
        }.ok_or(format!("{event} 未锁止"))?;
        check(fault["state"] == if event == "emergency" { "Stopped" } else { "Fault" }
            && fault["candidate"].is_null(), "故障或急停留有待执行命令")?;
        gate.movement.driver.disconnected = false;
        gate.worker(&json!({"kind":"model","model":1,"provider":"TensorRT"}));
        send_frame(&mut gate, 2, &NEXT);
        gate.buttons(&input(3, 0));
        gate.tick();
        check(gate.movement.driver.sent.is_empty(), "故障恢复后自行武装")?;
        gate.arm()?;
        gate.buttons(&input(3, 0));
        gate.tick();
        check(gate.movement.driver.sent.is_empty(), "人工重新武装时沿用已按住的组合")?;
        gate.buttons(&input(0, 0));
        gate.buttons(&input(3, 0));
        gate.tick();
        check(gate.movement.submitted == 1, "人工重新武装并重新按下后未恢复")?;
    }

    let mut gate = setup(MockKmBox::default())?;
    for sequence in 2..102 {
        gate.buttons(&input(0, 0));
        send_frame(&mut gate, sequence, &FIRST);
        gate.arm()?;
        gate.buttons(&input(3, 0));
        gate.disarm("mock rapid stop");
        gate.tick();
    }
    check(gate.movement.driver.sent.is_empty(), "快速启停后提交了旧命令")?;
    let mut gate = setup(MockKmBox::default())?;
    let physical = |buttons, report| {
        let mut event = input(buttons, 0);
        event["reports"] = json!(report);
        event["report_at_ms"] = json!(now_ms());
        event
    };
    gate.buttons(&physical(3, 10));
    gate.buttons(&physical(1, 11));
    gate.buttons(&physical(3, 10));
    gate.tick();
    check(gate.movement.driver.sent.is_empty(), "乱序报文重新激活已松开的组合")?;
    gate.buttons(&physical(3, 12));
    gate.tick();
    check(gate.movement.submitted == 1, "新序号的有效按键未恢复")?;
    Ok(json!({"result":"PASS","hardware":"simulated","rapid_start_stop_cycles":100,
        "strict_chord_and_release":true,"stale_input_and_video":true,"loss_and_rearm":true,
        "field_calibration_replayed":{"signed_scale":target["candidate"]["signed_scale"],"relative":target["candidate"]["relative"]},
        "out_of_order_report":true,
        "network_and_driver_failure":true,"emergency_stop":true,"expired_and_duplicate_commands":true,
        "rate_limit_and_latest_only":true,"dead_zone_smoothing_axis_limit":true,"target_switch_confirmation":true}))
}

#[test]
fn mock_transport_regression() { verify().unwrap(); }

#[test]
fn real_instant_lock_fires_single_snap_and_respects_cooldown() {
    let mut profile = real_profile(1, "一帧定位", 2, 1200, true);
    profile["classes"] = json!([1]);
    profile["gain_x"] = json!(1.0);
    profile["gain_y"] = json!(1.0);
    profile["tracking_gain"] = json!([1.0, 1.0]);
    profile["max_step"] = json!(400);
    profile["instant_lock"] = json!(true);
    profile["snap_cooldown_ms"] = json!(80);
    profile["lost_wait_ms"] = json!(120);
    profile["motion"] = json!({"algorithm":"pd","derivative_ms":[16,16],"prediction_ms":0,"slow_radius_px":40,
        "adaptive":true,"acquisition_gain":2.0,"transition_px":12});
    let mut gate = real_gate_for(vec![profile]);
    send_frame(&mut gate, 1, &[]);
    gate.buttons(&physical_input(0, 1));
    assert_eq!(gate.arm_real().unwrap()["mode"], "real");

    gate.buttons(&physical_input(2, 2));
    assert!(gate.movement.driver.takeover_requested);
    let far = [[480.0, 300.0, 520.0, 340.0, 0.95, 1.0]];
    let locked = send_frame(&mut gate, 2, &far).unwrap();
    assert_eq!(locked["candidate"]["relative"], json!([360, 0]));
    assert!(gate.wants_immediate_dispatch());
    assert!(gate.dispatch_live_now().is_none());
    assert_eq!(gate.movement.driver.sent, vec![RelativeMove { dx: 360, dy: 0 }]);

    // Pre-render frame inside the 80 ms cooldown must not fire a second snap.
    send_frame(&mut gate, 3, &far);
    assert!(!gate.wants_immediate_dispatch());
    gate.tick();
    assert_eq!(gate.movement.submitted, 1);

    // Post-snap shifted detection breaks old Track ID but hands off directly to fine tracking.
    let settled = [[305.0, 300.0, 345.0, 340.0, 0.95, 1.0]];
    send_frame(&mut gate, 4, &settled);
    let fine = gate.snapshot();
    assert_eq!(fine["candidate"]["control_phase"], "tracking");
    gate.tick_at(Instant::now() + Duration::from_millis(20));
    assert_eq!(gate.movement.submitted, 2);
}

pub(super) fn write_transport(report: u64, report_at_ms: u64) -> Result<(), String> {
    let stdout = std::io::stdout();
    let mut gate = setup(KmBoxPipe(stdout.lock()))?;
    gate.buttons(&input(1, 0));
    gate.tick();
    let mut chord = input(3, 0);
    chord["reports"] = json!(report);
    chord["report_at_ms"] = json!(report_at_ms);
    gate.buttons(&chord);
    send_frame(&mut gate, 2, &[[270., 328., 310., 368., 0.9, 1.]]);
    // The original target was lost. Two matching detections confirm the replacement.
    let replacement = [[268., 328., 308., 368., 0.9, 1.]];
    send_frame(&mut gate, 3, &replacement);
    send_frame(&mut gate, 4, &replacement);
    gate.tick();
    gate.buttons(&input(2, 0));
    gate.tick();
    check(gate.movement.submitted == 1, "模拟传输测试必须产生且只产生一条相对位移")
}
