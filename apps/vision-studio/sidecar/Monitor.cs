using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text;
using System.Web.Script.Serialization;
using VisionHardwareCheck;

internal static class MonitorHost
{
    static readonly object output = new object();
    static readonly JavaScriptSerializer json = new JavaScriptSerializer();
    static readonly Stopwatch clock = Stopwatch.StartNew();
    static long lastSent = -100;
    static KmBox.Snapshot previous;

    static void Emit(object message)
    {
        // The UDP worker must finish restoring the axes even if its parent closed stdout.
        try { lock (output) Console.WriteLine(json.Serialize(message)); }
        catch (IOException) { }
    }

    static void Publish(KmBox.Snapshot current)
    {
        long now = clock.ElapsedMilliseconds;
        const int updateIntervalMs = 100;
        bool freshNearDeadline = previous != null && current.Reports > previous.Reports && previous.Age >= 0 &&
            previous.Age + now - lastSent >= KmBox.ReportTimeoutMs - updateIntervalMs;
        if (previous != null && !freshNearDeadline && now - lastSent < updateIntervalMs && current.Connected == previous.Connected &&
            current.Monitoring == previous.Monitoring && current.Buttons == previous.Buttons &&
            current.Halted == previous.Halted && current.Busy == previous.Busy && current.Connection == previous.Connection &&
            current.Monitor == previous.Monitor && current.TraceActive == previous.TraceActive &&
            current.AxisStatus == previous.AxisStatus) return;
        previous = current;
        lastSent = now;
        Emit(new { kind = "kmbox", connected = current.Connected, monitoring = current.Monitoring,
            buttons = current.Buttons, combo = current.Combo, reports = current.Reports, age_ms = current.Age, busy = current.Busy,
            report_at_ms = current.Age >= 0 ? KmBox.EpochMs(current.LastReportAt) : 0,
            link_at_ms = current.Connected ? KmBox.EpochMs(current.LinkAt) : 0,
            longest_gap_ms = current.LongestGap, ignored_reports = current.IgnoredReports,
            heartbeat_acks = current.HeartbeatAcks, wire_trace_active = current.TraceActive,
            stationary_reports = current.StationaryReports, stationary_ms = current.StationaryDuration,
            stationary_max_gap_ms = current.StationaryMaxGap,
            connection = current.Connection, monitor = current.Monitor, halted = current.Halted,
            xy_status = current.AxisStatus });
    }

    static string Value(Dictionary<string, object> message, string key)
    {
        object value;
        return message.TryGetValue(key, out value) ? Convert.ToString(value) : "";
    }

#if KMBOX_AUTO_TRACKING
    static bool EnableAuto(KmBox device, Dictionary<string, object> message)
    {
        object rawEntries;
        if (message.TryGetValue("entries", out rawEntries))
        {
            var array = rawEntries as System.Collections.IList;
            if (array == null || array.Count < 1 || array.Count > 31) return false;
            var entries = new Dictionary<int, bool>();
            foreach (object item in array)
            {
                var entry = item as Dictionary<string, object>;
                object mask, maskAxes;
                if (entry == null || !entry.TryGetValue("mask", out mask) || !(mask is int) ||
                    !entry.TryGetValue("mask_axes", out maskAxes) || !(maskAxes is bool) ||
                    (int)mask < 1 || (int)mask > 31 || entries.ContainsKey((int)mask)) return false;
                entries.Add((int)mask, (bool)maskAxes);
            }
            return device.EnableAuto(entries);
        }
        int legacyMask = KmBox.LeftRight;
        string maskText = Value(message, "mask");
        if (!string.IsNullOrEmpty(maskText) && (!int.TryParse(maskText, out legacyMask) || legacyMask < 1 || legacyMask > 31))
            throw new ArgumentException("无效的自动跟随按键掩码");
        bool legacyMaskAxes = true;
        string maskAxesText = Value(message, "mask_axes");
        if (!string.IsNullOrEmpty(maskAxesText) && !bool.TryParse(maskAxesText, out legacyMaskAxes))
            throw new ArgumentException("无效的物理轴屏蔽设置");
        return device.EnableAuto(legacyMask, legacyMaskAxes);
    }
#endif

    static void Main()
    {
        Console.InputEncoding = Console.OutputEncoding = new UTF8Encoding(false);
        using (var device = new KmBox(text => Emit(new { kind = "log", text = text }), Publish))
        {
            string line;
            while ((line = Console.ReadLine()) != null)
            {
                try
                {
                    Dictionary<string, object> message;
                    lock (output) message = json.Deserialize<Dictionary<string, object>>(line);
                    string command = Value(message, "cmd");
                    if (command == "exit")
                    {
                        device.Emergency(false);
                        break;
                    }
                    switch (command)
                    {
                        case "connect":
                            IPEndPoint endpoint;
                            uint uuid;
                            if (!KmBox.ParseAddress(Value(message, "ip"), Value(message, "port"),
                                Value(message, "uuid"), out endpoint, out uuid))
                                throw new ArgumentException("请检查盒子 IPv4、命令端口和 8 位十六进制 UUID");
#if KMBOX_INTEGRATION_LOOPBACK
                            if (!IPAddress.IsLoopback(endpoint.Address))
                                throw new ArgumentException("集成测试仅允许本机模拟端口");
#endif
                            if (!device.Connect(endpoint, uuid))
                                throw new InvalidOperationException(device.Current.AxisStatus == "recovery_pending"
                                    ? "请先重连原 KMBox 确认恢复 X/Y，再切换设备"
                                    : "KMBox 正忙");
                            break;
                        case "monitor":
                            int port;
                            if (!int.TryParse(Value(message, "port"), out port) || port < 1024 || port > 49151)
                                throw new ArgumentException("监控端口须在 1024–49151");
                            if (!device.StartMonitor(port)) throw new InvalidOperationException("KMBox 正忙");
                            break;
                        case "stop_monitor":
                            if (!device.StopMonitor()) throw new InvalidOperationException("KMBox 正忙");
                            break;
                        case "trace_wire":
                            if (!device.StartWireTrace()) throw new InvalidOperationException("KMBox 正忙或已锁止");
                            break;
                        case "disconnect":
                            device.Emergency(true);
                            break;
#if KMBOX_AUTO_TRACKING
                        case "auto_enable":
                            Emit(new { kind = EnableAuto(device, message) ? "auto_available" : "auto_unavailable" });
                            break;
                        case "auto_takeover":
                            int triggerReport;
                            long takeoverId, triggerAt;
                            if (!long.TryParse(Value(message, "id"), out takeoverId) || takeoverId <= 0 ||
                                !int.TryParse(Value(message, "report"), out triggerReport) ||
                                !long.TryParse(Value(message, "report_at_ms"), out triggerAt))
                                throw new ArgumentException("无效的接管报文");
                            Action<string> takeover = status => Emit(new { kind = "auto_takeover_status", id = takeoverId, status = status });
                            int triggerMask;
                            bool accepted = message.ContainsKey("mask")
                                ? int.TryParse(Value(message, "mask"), out triggerMask) && triggerMask >= 1 && triggerMask <= 31 &&
                                    device.TakeOver(triggerMask, triggerReport, triggerAt, takeover)
                                : device.TakeOver(triggerReport, triggerAt, takeover);
                            if (!accepted) takeover("rejected");
                            break;
                        case "auto_stop":
                            device.StopAuto();
                            break;
#endif
#if KMBOX_INTEGRATION_LOOPBACK || KMBOX_AUTO_TRACKING
                        case "relative_move":
                            int dx, dy, holdMask, report;
                            long id, expires, reportAt;
                            if (!int.TryParse(Value(message, "dx"), out dx) || !int.TryParse(Value(message, "dy"), out dy)
                                || !long.TryParse(Value(message, "id"), out id) || !long.TryParse(Value(message, "expires_at_ms"), out expires)
                                || !int.TryParse(Value(message, "hold_mask"), out holdMask) || !int.TryParse(Value(message, "report"), out report)
                                || !long.TryParse(Value(message, "report_at_ms"), out reportAt))
                                throw new ArgumentException("无效的相对位移");
                            long submitted = clock.ElapsedMilliseconds;
                            Action<string> outcome = status => Emit(new { kind = "move_status", id = id, status = status,
                                dx = dx, dy = dy, elapsed_ms = clock.ElapsedMilliseconds - submitted });
                            if (!device.MoveHeld(dx, dy, id, expires, holdMask, report, reportAt, outcome)) outcome("rejected");
                            break;
#endif
                        default:
                            throw new ArgumentException("只读监控进程不支持此命令");
                    }
                }
                catch (Exception error)
                {
                    Emit(new { kind = "kmbox_error", error = error.Message });
                }
            }
        }
    }
}
