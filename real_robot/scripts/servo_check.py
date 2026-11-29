"""Raw Feetech STS3215 connectivity check for an SO-101 (bypasses RUA; no calibration needed).

  uv run python scripts/servo_check.py PORT            # read-only: ping + read all 6 servos
  uv run python scripts/servo_check.py PORT --wiggle   # also nudge the gripper (ID 6) (--ticks N, --reps R) slowly
"""
import sys, time
import serial

TORQUE, ACC, GOAL_POS, GOAL_SPEED, PRES_POS, VOLT, TEMP = 40, 41, 42, 46, 56, 62, 63
NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex", 4: "wrist_flex", 5: "wrist_roll", 6: "gripper"}


class Bus:
    def __init__(self, port):
        self.s = serial.Serial(port, 1_000_000, timeout=0.05)

    def _tx(self, sid, instr, params):
        body = [sid, len(params) + 2, instr, *params]
        self.s.reset_input_buffer()
        self.s.write(bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF]))

    def _rx(self, sid):
        h = self.s.read(5)  # FF FF id len err
        if len(h) < 5 or h[0] != 0xFF or h[1] != 0xFF or h[2] != sid:
            return None
        rest = self.s.read(h[3] - 1)
        if (~sum([h[2], h[3], h[4], *rest[:-1]])) & 0xFF != rest[-1]:
            return None
        return list(rest[:-1])

    def ping(self, sid):
        self._tx(sid, 0x01, []); return self._rx(sid) is not None

    def read(self, sid, addr, n):
        self._tx(sid, 0x02, [addr, n]); d = self._rx(sid)
        if d is None: raise IOError(f"no reply from servo {sid}")
        return d[0] if n == 1 else d[0] | d[1] << 8

    def write(self, sid, addr, value, n):
        self._tx(sid, 0x03, [addr, *(value.to_bytes(n, "little"))]); self._rx(sid)


def main():
    port, wiggle = sys.argv[1], "--wiggle" in sys.argv
    ticks = int(sys.argv[sys.argv.index("--ticks") + 1]) if "--ticks" in sys.argv else 100
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1
    bus = Bus(port)
    ok = True
    for sid, name in NAMES.items():
        if not bus.ping(sid):
            print(f"  {sid} {name:14s} NO RESPONSE"); ok = False; continue
        pos = bus.read(sid, PRES_POS, 2) & 0x7FFF
        print(f"  {sid} {name:14s} pos={pos:4d}/4095  {bus.read(sid, VOLT, 1)/10:.1f} V  {bus.read(sid, TEMP, 1)} C")
    if not ok or not wiggle:
        return
    g = 6
    start = bus.read(g, PRES_POS, 2) & 0x7FFF
    bus.write(g, GOAL_POS, start, 2)       # hold current pose first: no jump on torque-on
    bus.write(g, GOAL_SPEED, 300, 2)       # slow
    bus.write(g, ACC, 20, 1)
    bus.write(g, TORQUE, 1, 1)
    try:
        for target in (start + ticks, start) * reps:
            target = max(0, min(4095, target))
            bus.write(g, GOAL_POS, target, 2)
            time.sleep(0.4 + abs(ticks) / 300)
            measured = bus.read(g, PRES_POS, 2) & 0x7FFF
            print(f"  gripper -> {target}, measured {measured}")
            if abs(measured - target) > 60:  # blocked (hard stop / object): back off and quit
                print("  STALL: gripper did not reach target; returning to start")
                bus.write(g, GOAL_POS, start, 2); time.sleep(1.5)
                break
    finally:
        bus.write(g, TORQUE, 0, 1)
        print("  gripper torque off")


if __name__ == "__main__":
    main()
