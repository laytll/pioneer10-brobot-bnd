import subprocess
import time
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Hysteresis fan controller for Firefly ITX-3588J")
    parser.add_argument("--low-threshold", type=int, default=30, help="Low temperature threshold (°C) for switching fan to LOW")
    parser.add_argument("--high-threshold", type=int, default=45, help="High temperature threshold (°C) for switching fan to HIGH")
    parser.add_argument("--high", type=int, required=True, help="High fan speed value")
    parser.add_argument("--low", type=int, required=True, help="Low fan speed value")
    parser.add_argument("--interval", type=int, default=1, help="Check interval in seconds (default: 1)")
    return parser.parse_args()

def get_temperature(temp_script):
    try:
        result = subprocess.check_output([temp_script])
        last_line = result.decode().strip().split('\n')[-1]
        return int(last_line)
    except Exception as e:
        print("Failed to read temperature:", e)
        return None

def kill_old_fan_controls():
    try:
        result = subprocess.check_output(
            "ps auxf | grep -v -e grep | grep -e fan_control | awk '{print $2}'",
            shell=True,
            executable="/bin/bash"
        )
        pids = result.decode().strip().split('\n')
        for pid in pids:
            if pid.isdigit():
                subprocess.run(["sudo", "kill", "-9", pid])
    except Exception as e:
        print("Failed to kill old fan_control processes:", e)

def start_fan(speed, fan_control_bin, board_model):
    subprocess.Popen(
        ["sudo", fan_control_bin, board_model, str(speed)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

def main():
    args = parse_args()

    TEMP_SCRIPT = "/home/aetina/ll-tests/fan/read_temp.sh"
    FAN_CONTROL = "/usr/bin/firefly_fan_control"
    BOARD_MODEL = "ITX-3588J"

    fan_state = None  # 'high' or 'low'

    while True:
        temp = get_temperature(TEMP_SCRIPT)
        if temp is None:
            time.sleep(args.interval)
            continue

        if temp >= args.high_threshold and fan_state != 'high':
            print(f"[INFO] Temp {temp} ≥ {args.high_threshold} → HIGH fan")
            kill_old_fan_controls()
            start_fan(args.high, FAN_CONTROL, BOARD_MODEL)
            fan_state = 'high'

        elif temp <= args.low_threshold and fan_state != 'low':
            print(f"[INFO] Temp {temp} ≤ {args.low_threshold} → LOW fan")
            kill_old_fan_controls()
            start_fan(args.low, FAN_CONTROL, BOARD_MODEL)
            fan_state = 'low'

        else:
            print(f"[DEBUG] Temp {temp} — Fan remains {fan_state}")

        time.sleep(args.interval)

if __name__ == "__main__":
    main()