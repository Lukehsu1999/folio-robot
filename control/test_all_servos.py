
import time
from pylx16a.lx16a import LX16A

PORT = "/dev/ttyUSB0"
TEST_ANGLE = 10
MOVE_TIME = 1500

SERVO_MAP = {
    1: "Left Front Knee",
    2: "Left Front Hip",
    3: "Right Back Knee",
    4: "Right Back Hip",
    5: "Right Front Knee",
    6: "Right Front Hip",
    7: "Left Back Hip",
    8: "Left Back Knee",
}

front_direction = {
    1: +1,
    2: +1,
    3: -1,
    4: -1,
    5: +1,
    6: +1,
    7: -1,
    8: -1,
}

LX16A.initialize(PORT)

servos = {}
start_angles = {}
target_angles = {}

print("=== FOLIO FORWARD MOVEMENT TEST ===")

# Read current servo positions
for sid, name in SERVO_MAP.items():
    servo = LX16A(sid)
    servos[sid] = servo

    start = servo.get_physical_angle()
    target = start + front_direction[sid] * TEST_ANGLE

    if not 0 <= target <= 240:
        raise ValueError(
            f"Servo {sid}: target {target:.2f} out of range"
        )

    start_angles[sid] = start
    target_angles[sid] = target

    print(
        f"Servo {sid} ({name}): "
        f"{start:.2f} -> {target:.2f}"
    )

input("\nConfirm clearance. Press Enter to move forward...")

# Move all eight servos
for sid, servo in servos.items():
    servo.move(target_angles[sid], time=MOVE_TIME)

time.sleep(MOVE_TIME / 1000 + 0.5)

print("\n=== Current Positions ===")
for sid, servo in servos.items():
    print(
        f"Servo {sid}: "
        f"{servo.get_physical_angle():.2f}°"
    )

input("\nPress Enter to return to starting positions...")

# Return to starting positions
for sid, servo in servos.items():
    servo.move(start_angles[sid], time=MOVE_TIME)

time.sleep(MOVE_TIME / 1000 + 0.5)

print("\n=== Final Positions ===")
for sid, servo in servos.items():
    print(
        f"Servo {sid}: "
        f"{servo.get_physical_angle():.2f}°"
    )

print("\nTest completed!")
