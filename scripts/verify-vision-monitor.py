"""Exercise the read-only and integration builds against a loopback KMBox fixture."""

import json
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def local_monitor_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for port in range(24100, 24200):
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass
    raise RuntimeError("No test monitor port is available")


def verify(executable, output, controller=None, auto_tracking=False, hold_diagnostics=False):
    events = queue.Queue()
    commands = []
    moves = queue.Queue()
    delay_preflight = threading.Event()
    drop_move_ack = threading.Event()
    drop_monitor_ack = threading.Event()
    delay_mask_ack = threading.Event()
    drop_mask_ack = threading.Event()
    mask_commands = queue.Queue()
    preflights = queue.Queue()
    stopping = threading.Event()
    hold_result = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as fake:
        fake.bind(("127.0.0.1", 0))
        fake.settimeout(0.05)

        def ack():
            while not stopping.is_set():
                try:
                    packet, source = fake.recvfrom(2048)
                except TimeoutError:
                    continue
                if len(packet) >= 16:
                    opcode, = struct.unpack_from("<I", packet, 12)
                    commands.append(opcode)
                    if opcode == 0x23234343:
                        _, flags, sequence, _ = struct.unpack_from("<IIII", packet)
                        mask_commands.put((flags, packet[:16], source))
                        if drop_mask_ack.is_set():
                            continue
                        if delay_mask_ack.is_set() and flags & 0x60:
                            delay_mask_ack.clear()
                            wrong_sequence = struct.pack("<I", sequence + 1)
                            fake.sendto(packet[:8] + wrong_sequence + packet[12:16], source)
                            continue
                    if opcode == 0xaede7345:
                        moves.put(packet[16:])
                        if drop_move_ack.is_set():
                            continue
                    if opcode == 0x27388020 and delay_preflight.is_set():
                        delay_preflight.clear()
                        preflights.put((packet[:16], source))
                        continue
                    if opcode == 0x27388020 and drop_monitor_ack.is_set():
                        continue
                    fake.sendto(packet[:16], source)

        listener = threading.Thread(target=ack, daemon=True)
        listener.start()
        try:
            with subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW) as child:
                def read():
                    for line in child.stdout:
                        events.put(json.loads(line))

                threading.Thread(target=read, daemon=True).start()

                def send(command, **fields):
                    child.stdin.write(json.dumps({"cmd": command, **fields}) + "\n")
                    child.stdin.flush()

                def wait(predicate):
                    deadline = time.monotonic() + 4
                    while time.monotonic() < deadline:
                        event = events.get(timeout=max(0.001, deadline - time.monotonic()))
                        if predicate(event):
                            return event
                    raise AssertionError("Missing expected monitor status")

                def keys(mask, *, idle=False):
                    fake.sendto(bytes((1, mask)) + bytes(18), ("127.0.0.1", port))
                    return wait(lambda item: item.get("buttons") == mask and (not idle or not item.get("busy")))

                def long_holds():
                    send("trace_wire")
                    wait(lambda item: item.get("wire_trace_active"))
                    periods = []
                    for mask in (1, 2, 3):
                        report = keys(mask)
                        began = time.monotonic()
                        first = report
                        while time.monotonic() - began < 5:
                            time.sleep(0.54)
                            fake.sendto(bytes((1, mask)) + bytes(18), ("127.0.0.1", port))
                            updated = wait(lambda item: item.get("kind") == "kmbox" and
                                           (item["reports"] > report["reports"] or item["buttons"] == -1))
                            assert updated["buttons"] == mask and updated["report_at_ms"] > report["report_at_ms"], updated
                            assert updated["combo"] == (mask == 3), updated
                            report = updated
                        periods.append({"mask": mask, "seconds": round(time.monotonic() - began, 2),
                                        "physical_reports": report["reports"] - first["reports"] + 1})
                        released = keys(2 if mask == 3 else 0)
                        assert not released["combo"], released
                        keys(0)

                    assert keys(3)["combo"]
                    assert not keys(1)["combo"]
                    held = keys(3)
                    ack = struct.pack("<IIII", 0x1234ABCD, 0xAA550000 | port, 17, 0x27388020)
                    fake.sendto(ack, ("127.0.0.1", port))
                    expired = wait(lambda item: item.get("age_ms", -1) > 1200 and item.get("buttons") == -1)
                    assert expired["reports"] == held["reports"] and expired["report_at_ms"] == held["report_at_ms"], expired
                    assert expired["heartbeat_acks"] > held["heartbeat_acks"] and expired["ignored_reports"] > 0, expired
                    assert not expired["combo"]
                    assert not keys(3)["combo"]  # A late same-mask frame cannot restart the combo.
                    keys(0)
                    send("auto_enable")
                    wait(lambda item: item.get("kind") == "kmbox_error")
                    send("relative_move", dx=10, dy=0)
                    wait(lambda item: item.get("kind") == "kmbox_error")
                    drop_monitor_ack.set()
                    saved = wait(lambda item: item.get("text", "").startswith("KMBox 报文记录已保存"))
                    path = Path(saved["text"].split(" · ")[1])
                    trace = path.read_text(encoding="utf-8")
                    assert "local_sequence=" in trace and "mask=3" in trace and "mouse_bytes=" in trace
                    assert "monitor_ack size=16" in trace and "refreshes_physical=false" in trace
                    assert "ignored_monitor_datagram size=16" in trace and "reason=no_fresh_physical_report" in trace
                    assert "lockout reason=transport_failure" in trace
                    fault = wait(lambda item: item.get("kind") == "kmbox" and not item["connected"] and item["halted"])
                    assert not fault["combo"] and fault["buttons"] == -1
                    drop_monitor_ack.clear()
                    send("connect", ip="127.0.0.1", port=fake.getsockname()[1], uuid="1234ABCD")
                    wait(lambda item: item.get("connected"))
                    send("monitor", port=port)
                    wait(lambda item: item.get("monitoring"))
                    assert not keys(3)["combo"]
                    hold_result.update({"periodic_full_state_holds": periods, "release_each_key": True,
                                        "heartbeat_only_state_expires": True, "expiry_age_ms": expired["age_ms"],
                                        "lost_release_lockout": True, "network_lockout": True,
                                        "combined_hold_not_reused_after_reconnect": True,
                                        "udp_trace_verified": True, "automatic_movement_disabled": True})

                def status(command_id, expected):
                    event = wait(lambda item: item.get("kind") == "move_status" and item["id"] == command_id)
                    assert event["status"] == expected, event

                def auto_intent(command_id, held, *, lifetime=45, mask=3, dx=1, dy=-1):
                    send("relative_move", dx=dx, dy=dy, id=command_id,
                         expires_at_ms=time.time_ns() // 1_000_000 + lifetime, hold_mask=mask,
                         report=held["reports"], report_at_ms=held["report_at_ms"])

                def auto_arm(*, idle_timeout=False):
                    keys(0, idle=True)
                    send("auto_enable")
                    wait(lambda item: item.get("kind") == "auto_available")
                    if idle_timeout:
                        wait(lambda item: item.get("buttons") == -1 and item.get("age_ms", 0) > 1200)
                    assert keys(1)["xy_status"] == "restored"
                    return keys(3, idle=True)

                def take_over(takeover_id, held, *, mask=None):
                    fields = {} if mask is None else {"mask": mask}
                    send("auto_takeover", id=takeover_id, report=held["reports"], report_at_ms=held["report_at_ms"], **fields)

                def takeover_status(takeover_id, expected):
                    event = wait(lambda item: item.get("kind") == "auto_takeover_status" and item["id"] == takeover_id)
                    assert event["status"] == expected, event

                def mask_packet(expected):
                    flags, packet, destination = mask_commands.get(timeout=2)
                    assert flags == expected, (flags, expected)
                    return packet, destination

                def axes_status(expected):
                    return wait(lambda item: item.get("xy_status") == expected and not item.get("busy"))

                try:
                    send("connect", ip="127.0.0.1", port=fake.getsockname()[1], uuid="1234ABCD")
                    wait(lambda item: item.get("connected"))
                    port = local_monitor_port()
                    send("monitor", port=port)
                    wait(lambda item: item.get("monitoring"))
                    for buttons in (1, 2, 4, 8, 16, 3, 2, 0):
                        keys(buttons)
                    if hold_diagnostics:
                        long_holds()
                    if auto_tracking:
                        mask_packet(0)
                        held = keys(3, idle=True)
                        auto_intent(1, held)
                        status(1, "rejected")
                        held = auto_arm(idle_timeout=True)
                        assert mask_commands.empty()
                        delay_mask_ack.set()
                        take_over(1, held)
                        packet, destination = mask_packet(0x60)
                        auto_intent(2, held)
                        status(2, "rejected")
                        assert moves.empty()
                        fake.sendto(packet, destination)
                        takeover_status(1, "acknowledged")
                        auto_intent(2, held)
                        payload = moves.get(timeout=2)
                        status(2, "acknowledged")
                        expected = bytearray(56)
                        struct.pack_into("<ii", expected, 4, 1, -1)
                        assert payload == expected, payload
                        auto_intent(2, held)
                        status(2, "rejected")
                        auto_intent(3, held, lifetime=-1)
                        status(3, "rejected")
                        keys(2)
                        mask_packet(0)
                        axes_status("restored")
                        auto_intent(4, held)
                        status(4, "rejected")

                        held = auto_arm()
                        delay_mask_ack.set()
                        take_over(2, held)
                        packet, destination = mask_packet(0x60)
                        keys(1)
                        fake.sendto(packet, destination)
                        takeover_status(2, "cancelled")
                        mask_packet(0)
                        axes_status("restored")

                        held = auto_arm()
                        take_over(3, held)
                        mask_packet(0x60)
                        takeover_status(3, "acknowledged")
                        wait(lambda item: item.get("buttons") == 3 and item.get("age_ms", 0) > 1300
                             and item.get("connected") and item.get("monitoring") and item.get("xy_status") == "masked")
                        auto_intent(5, held)
                        moves.get(timeout=2)
                        status(5, "acknowledged")
                        keys(2)
                        mask_packet(0)
                        axes_status("restored")
                        auto_intent(6, held)
                        status(6, "rejected")

                        held = auto_arm()
                        take_over(4, held)
                        mask_packet(0x60)
                        takeover_status(4, "acknowledged")
                        drop_mask_ack.set()
                        send("auto_stop")
                        mask_packet(0)
                        assert not axes_status("recovery_pending")["connected"]
                        auto_intent(7, held)
                        status(7, "rejected")
                        drop_mask_ack.clear()
                        send("connect", ip="127.0.0.1", port=fake.getsockname()[1], uuid="1234ABCD")
                        mask_packet(0)
                        assert axes_status("restored")["connected"]
                        send("monitor", port=port)
                        wait(lambda item: item.get("monitoring"))

                        held = auto_arm()
                        take_over(5, held)
                        mask_packet(0x60)
                        takeover_status(5, "acknowledged")
                        drop_move_ack.set()
                        auto_intent(8, held)
                        assert moves.get(timeout=2) == expected
                        status(8, "fault")
                        mask_packet(0)
                        wait(lambda item: item.get("kind") == "kmbox" and not item["connected"] and not item["busy"])

                        drop_move_ack.clear()
                        send("connect", ip="127.0.0.1", port=fake.getsockname()[1], uuid="1234ABCD")
                        mask_packet(0)
                        wait(lambda item: item.get("connected"))
                        send("monitor", port=port)
                        wait(lambda item: item.get("monitoring"))
                        keys(0, idle=True)
                        send("auto_enable", mask=2, mask_axes=False)
                        wait(lambda item: item.get("kind") == "auto_available")
                        held_right = keys(2, idle=True)
                        take_over(6, held_right)
                        takeover_status(6, "acknowledged")
                        assert mask_commands.empty()
                        send("relative_move", dx=2, dy=-1, id=9,
                             expires_at_ms=time.time_ns() // 1_000_000 + 45, hold_mask=2,
                             report=held_right["reports"], report_at_ms=held_right["report_at_ms"])
                        moves.get(timeout=2)
                        status(9, "acknowledged")
                        keys(0)
                        assert mask_commands.empty()
                        assert axes_status("restored")["xy_status"] == "restored"

                        entries = [{"mask": 2, "mask_axes": True}, {"mask": 8, "mask_axes": False}]
                        keys(8, idle=True)
                        send("auto_enable", entries=entries)
                        wait(lambda item: item.get("kind") == "auto_unavailable")
                        keys(1, idle=True)  # The unbound left button does not block arming.
                        send("auto_enable", entries=entries + [entries[0]])
                        wait(lambda item: item.get("kind") == "auto_unavailable")
                        send("auto_enable", entries=entries)
                        wait(lambda item: item.get("kind") == "auto_available")
                        held = keys(3, idle=True)
                        take_over(7, held)
                        takeover_status(7, "rejected")  # Multiple entries require explicit mask.
                        take_over(8, held, mask=1)
                        takeover_status(8, "rejected")  # Physically held, but unauthorized.
                        take_over(9, held, mask=8)
                        takeover_status(9, "rejected")  # Authorized, but not held.
                        auto_intent(10, held, mask=2)
                        status(10, "rejected")
                        take_over(10, held, mask=2)
                        mask_packet(0x60)
                        takeover_status(10, "acknowledged")
                        held = keys(11, idle=True)
                        take_over(11, held, mask=8)
                        takeover_status(11, "rejected")
                        auto_intent(11, held, mask=8)
                        status(11, "rejected")
                        auto_intent(12, held, mask=2)
                        assert moves.get(timeout=2) == expected
                        status(12, "acknowledged")
                        keys(9)
                        mask_packet(0)
                        axes_status("restored")
                        send("auto_enable", entries=entries)
                        wait(lambda item: item.get("kind") == "auto_unavailable")  # Side is still held.
                        keys(1, idle=True)
                        send("auto_enable", entries=entries)
                        wait(lambda item: item.get("kind") == "auto_available")
                        held = keys(9, idle=True)
                        take_over(12, held, mask=8)
                        takeover_status(12, "acknowledged")
                        auto_intent(13, held, mask=8)
                        assert moves.get(timeout=2) == expected
                        status(13, "acknowledged")
                        auto_intent(14, held, mask=8, dx=180, dy=-120)
                        snap_expected = bytearray(56)
                        struct.pack_into("<ii", snap_expected, 4, 180, -120)
                        assert moves.get(timeout=2) == snap_expected
                        status(14, "acknowledged")
                        keys(1, idle=True)
                        assert mask_commands.empty()
                        assert axes_status("restored")["xy_status"] == "restored"
                    elif controller:
                        held = keys(3, idle=True)
                        command = subprocess.check_output([str(controller), "--verify-kmbox-commands",
                                                           str(held["reports"]), str(held["report_at_ms"])],
                                                          creationflags=subprocess.CREATE_NO_WINDOW,
                                                          encoding="utf-8", timeout=5)
                        request = json.loads(command)
                        assert (request["cmd"], request["dx"], request["dy"], request["hold_mask"], request["report"]) == (
                            "relative_move", -24, 24, 3, held["reports"]), command
                        child.stdin.write(command)
                        child.stdin.flush()
                        payload = moves.get(timeout=2)
                        status(1, "acknowledged")
                        expected = bytearray(56)
                        struct.pack_into("<ii", expected, 4, -24, 24)
                        assert payload == expected, payload
                        request.pop("cmd")

                        def intent(command_id, held, *, lifetime=45, mask=3):
                            fields = {**request, "id": command_id, "expires_at_ms": time.time_ns() // 1_000_000 + lifetime,
                                      "hold_mask": mask, "report": held["reports"], "report_at_ms": held["report_at_ms"]}
                            send("relative_move", **fields)

                        intent(1, held)
                        status(1, "rejected")
                        intent(2, held, lifetime=-1)
                        status(2, "rejected")
                        intent(3, held, mask=0)
                        status(3, "rejected")
                        keys(1)
                        pressed_again = keys(3, idle=True)
                        intent(4, held)
                        status(4, "cancelled")

                        delay_preflight.set()
                        intent(5, pressed_again)
                        response, destination = preflights.get(timeout=1)
                        keys(2)
                        keys(3)
                        fake.sendto(response, destination)
                        status(5, "cancelled")

                        keys(1)
                        fresh_hold = keys(3, idle=True)
                        delay_preflight.set()
                        intent(6, fresh_hold)
                        response, destination = preflights.get(timeout=1)
                        time.sleep(0.06)
                        fake.sendto(response, destination)
                        status(6, "cancelled")
                    if not auto_tracking and not hold_diagnostics:
                        wait(lambda item: item.get("buttons") == -1 and item.get("age_ms", 0) >= 1200)
                        if controller:
                            intent(7, fresh_hold)
                            status(7, "rejected")
                        else:
                            send("relative_move", dx=10, dy=0)
                            wait(lambda item: item["kind"] == "kmbox_error")
                        send("stop_monitor")
                        wait(lambda item: item.get("monitoring") is False)
                finally:
                    send("exit")
                    child.wait(timeout=5)
        finally:
            stopping.set()
            listener.join()
    expected_commands = {0xaf3c2828, 0x27388020}
    if auto_tracking:
        expected_commands.add(0x23234343)
    if auto_tracking or controller:
        expected_commands.add(0xaede7345)
        assert commands.count(0xaede7345) == (7 if auto_tracking else 1)
    assert set(commands) == expected_commands, commands
    result = {"status": "PASS", "input": "simulated UDP device", "physical_keys": 5,
              "stale_report_locks": True, "move_rejected": True,
              "relative_move_transport": "loopback" if controller or auto_tracking else "locked in release",
              "opcodes_observed": [f"{value:#010x}" for value in sorted(set(commands))]}
    if hold_diagnostics:
        result.update(hold_result)
    else:
        result.update({"arming_stop_and_missing_ack": auto_tracking,
                       "stationary_hold_while_link_alive": auto_tracking,
                       "terminal_status_duplicate_expiry_and_release": bool(controller) or auto_tracking})
    if auto_tracking:
        result.update({"movement_requires_matching_mask_ack": True, "release_before_mask_ack_restores_axes": True,
                       "restore_ack_required_on_reconnect": True, "multi_entry_standby": True,
                       "per_entry_axis_masking": True, "unregistered_takeover_rejected": True})
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    auto_tracking = len(sys.argv) > 3 and sys.argv[3] == "--auto-tracking"
    hold_diagnostics = len(sys.argv) > 3 and sys.argv[3] == "--hold-diagnostics"
    verify(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(),
           Path(sys.argv[3]).resolve() if len(sys.argv) > 3 and not (auto_tracking or hold_diagnostics) else None,
           auto_tracking, hold_diagnostics)
