from pymavlink import mavutil
from ultralytics import YOLO
import cv2, math, time, os, keyboard
from collections import defaultdict
from maniquin import maniquin

# ----------------- CONFIG -----------------
MAVLINK_CONN = "tcp:127.0.0.1:5763"
YOLO_MODEL = "dronekit/best.pt"
TARGET_ALT = 8.0  # used only for fallback if no altitude available

SENSOR_WIDTH_MM = 7.6
FOCAL_LENGTH_MM = 4.4
PRECISION = 5  # rounding precision for geo-tags (~1.1 m accuracy)

# ----------------- MAVLINK CONNECTION (vehicle) -----------------
print("🔌 Connecting to vehicle...")
vehicle = mavutil.mavlink_connection(MAVLINK_CONN)
vehicle.wait_heartbeat()
print("✅ Connected to system (System ID:", vehicle.target_system, ")")

vehicle.mav.request_data_stream_send(
    vehicle.target_system, vehicle.target_component,
    mavutil.mavlink.MAV_DATA_STREAM_ALL,
    2, 1
)

# ----------------- LOAD YOLO MODEL -----------------
model = YOLO(YOLO_MODEL)

# ----------------- WAIT FOR TAKEOFF -----------------
print("🕓 Waiting for mission takeoff to start (monitoring GLOBAL_POSITION_INT)...")
takeoff_detected = False
while True:
    msg = vehicle.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=1)
    if not msg:
        continue
    alt = msg.relative_alt / 1000.0
    if alt > 0.5 and not takeoff_detected:
        takeoff_detected = True
        print("🚀 Takeoff initiated...")
    if takeoff_detected:
        print(f"   Current Altitude: {alt:.2f} m", end="\r")
        if alt >= TARGET_ALT - 0.5:
            print(f"\n✅ Target altitude {TARGET_ALT} m reached (Current: {alt:.2f} m)")
            break
    time.sleep(0.5)

print("✅ Takeoff complete! Starting camera...")

# ----------------- CAMERA INITIALIZATION -----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open camera.")
    exit()

os.makedirs("detections", exist_ok=True)
os.makedirs("For_Verification", exist_ok=True)

object_counts = defaultdict(int)
geo_tags = {}  # {class_name: set((lat, lon), ...)}
flag = False
DROP_COOLDOWN = 20
last_drop_time = 0

# ----------------- SUPPORT FUNCTIONS -----------------
def recv_global_position_int(timeout=1):
    return vehicle.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=timeout)

def get_current_location():
    msg = recv_global_position_int(timeout=1)
    if msg:
        lat = msg.lat / 1e7
        lon = msg.lon / 1e7
        alt = msg.relative_alt / 1000.0
        return lat, lon, alt
    return None

def get_current_altitude():
    cur = get_current_location()
    return cur[2] if cur else TARGET_ALT

def get_heading():
    msg = vehicle.recv_match(type="VFR_HUD", blocking=True, timeout=0.5)
    if msg and hasattr(msg, "heading"):
        return float(msg.heading)
    msg2 = recv_global_position_int(timeout=0.5)
    if msg2 and hasattr(msg2, "hdg"):
        return float(msg2.hdg) / 100.0
    return 0.0

def mode_set_and_wait(mode_name, timeout=6):
    mode_map = vehicle.mode_mapping()
    if mode_name not in mode_map:
        print(f"❌ Mode {mode_name} not supported!")
        return False
    mode_id = mode_map[mode_name]
    vehicle.mav.set_mode_send(vehicle.target_system,
                              mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                              mode_id)
    start = time.time()
    while time.time() - start < timeout:
        hb = vehicle.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if not hb:
            continue
        if mavutil.mode_string_v10(hb) == mode_name:
            print(f"✅ Mode changed to {mode_name}")
            return True
    print(f"⚠️ Mode change to {mode_name} timed out.")
    return False

def goto_location(lat, lon, alt):
    vehicle.mav.set_position_target_global_int_send(
        0, vehicle.target_system, vehicle.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        int(0b110111111000),
        int(lat * 1e7), int(lon * 1e7), alt,
        0, 0, 0,
        0, 0, 0,
        0, 0
    )

def get_distance_meters(loc1, loc2):
    lat1, lon1 = loc1[0], loc1[1]
    lat2, lon2 = loc2[0], loc2[1]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    return math.sqrt((dlat * 1.113195e5) ** 2 + (dlon * 1.113195e5) ** 2)

def get_target_location(current_location, offset_east_m, offset_north_m):
    R = 6378137.0
    dLat = offset_north_m / R
    dLon = offset_east_m / (R * math.cos(math.pi * current_location[0] / 180.0))
    newlat = current_location[0] + (dLat * 180 / math.pi)
    newlon = current_location[1] + (dLon * 180 / math.pi)
    return (newlat, newlon, current_location[2])

def camera_to_uav(x_cam, y_cam):
    return -y_cam, x_cam

def uav_to_ne(x_uav, y_uav, yaw_rad):
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    north = x_uav * c - y_uav * s
    east = x_uav * s + y_uav * c
    return north, east

def compute_target_location(object_centerx, object_centery, frame_width, frame_height, vehicle_conn):
    image_centerx = frame_width // 2
    image_centery = frame_height // 2
    altitude_m = get_current_altitude()
    GSD = (SENSOR_WIDTH_MM * altitude_m) / (FOCAL_LENGTH_MM * frame_width)

    x_cam = (object_centerx - image_centerx) * GSD
    y_cam = (object_centery - image_centery) * GSD

    x_uav, y_uav = camera_to_uav(x_cam, y_cam)
    yaw_rad = math.radians(get_heading())
    north_offset, east_offset = uav_to_ne(x_uav, y_uav, yaw_rad)

    current_location = get_current_location()
    if current_location is None:
        raise RuntimeError("No GPS available to compute target location.")
    return get_target_location(current_location, east_offset, north_offset)

# ----------------- PAYLOAD FUNCTION -----------------
def payload_drop(vehicle_conn, cap, model, box, frame):
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    h, w = frame.shape[:2]

    target_lat, target_lon, target_alt = compute_target_location(cx, cy, w, h, vehicle_conn)
    print(f"📍 Target GPS: {target_lat:.7f}, {target_lon:.7f}")

    print("🕹 Switching to GUIDED mode...")
    if not mode_set_and_wait("GUIDED", timeout=6):
        print("⚠️ Failed to enter GUIDED, aborting payload approach.")
        return False

    print("✈️ Navigating toward target...")
    goto_location(target_lat, target_lon, target_alt)

    while True:
        cur = get_current_location()
        if cur is None:
            time.sleep(0.2)
            continue
        dist = get_distance_meters(cur, (target_lat, target_lon, target_alt))
        print(f"Distance to target: {dist:.2f} m", end="\r")
        if dist < 0.8:
            print("\n✅ Object reached.")
            break
        time.sleep(0.5)

    print("🔍 Verifying pool presence...")
    verify_start = time.time()
    verified = False
    while time.time() - verify_start < 5:
        ret, vframe = cap.read()
        if not ret:
            continue
        results = model(vframe, conf=0.5)
        annotated = vframe.copy()
        found_pool = False
        if results and results[0].boxes:
            for box2 in results[0].boxes:
                cls_id = int(box2.cls[0])
                label = model.names[cls_id]
                if label == "CUBE":
                    found_pool = True
                bx1, by1, bx2, by2 = map(int, box2.xyxy[0])
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                cv2.putText(annotated, label, (bx1, by1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Drone Camera Feed", annotated)
        cv2.imwrite(f"For_Verification/detect_{int(time.time())}.jpg", annotated)
        cv2.waitKey(1)

        if found_pool:
            print("🎯 Pool verified — dropping payload (simulated).")
            maniquin(vehicle, cap, (x1, y1, x2, y2))
            verified = True
            break
        else:
            print("pool not present")

    print("🔁 Switching to AUTO mode...")
    mode_set_and_wait("AUTO", timeout=6)
    return verified

# ----------------- MAIN DETECTION LOOP -----------------
print("🎥 Starting camera feed and object detection...")
while True:
    if keyboard.is_pressed("q"):
        print("🛑 Stopping feed (keyboard interrupt).")
        break

    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not received, retrying...")
        time.sleep(0.1)
        continue

    results = model(frame)
    annotated = frame.copy()

    if results and results[0].boxes:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            object_counts[label] += 1

            # ---------- GEO-TAGGING PER CLASS ----------
            loc = get_current_location()
            if loc:
                lat, lon, alt = loc
                rounded_tag = (round(lat, PRECISION), round(lon, PRECISION))
                if label not in geo_tags:
                    geo_tags[label] = set()
                if rounded_tag not in geo_tags[label]:
                    geo_tags[label].add(rounded_tag)
                    print(f"🆕 New {label} detected at {rounded_tag}")
                else:
                    print(f"🔁 {label} already detected at {rounded_tag}")

        filename = f"detections/detect_{int(time.time())}.jpg"
        cv2.imwrite(filename, annotated)
        print(f"🎯 Frame processed → {filename}")

    cv2.imshow("Drone Camera Feed", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
vehicle.close()
print("✅ Detection session ended.")

# ----------------- GEO-TAG SUMMARY -----------------
print("\n📊 Geo-tag Summary:")
for cls, tags in geo_tags.items():
    print(f"{cls}: {len(tags)} unique locations")
    for t in tags:
        print(f"   {t}")
