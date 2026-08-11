import cv2
import face_recognition
import os
import csv
from datetime import datetime
import time


# =========================
# Load known faces
# =========================

known_face_encodings = []
known_face_names = []

for filename in os.listdir("known_faces"):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        image_path = os.path.join("known_faces", filename)

        image = face_recognition.load_image_file(image_path)

        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:

            known_face_encodings.append(encodings[0])

            name = os.path.splitext(filename)[0]

            known_face_names.append(name)

            print("Loaded:", name)


# =========================
# Create history folders
# =========================

os.makedirs("history/known", exist_ok=True)
os.makedirs("history/unknown", exist_ok=True)


# =========================
# Create history.csv automatically
# =========================

csv_file = "history.csv"

if not os.path.exists(csv_file):

    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Name",
            "Status",
            "Date",
            "Time",
            "Photo"
        ])


# =========================
# Counters
# =========================

known_count = 0
unknown_count = 0

last_saved = {}


# =========================
# Start webcam
# =========================

video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():

    print("Could not open webcam!")
    exit()


print("Webcam started!")
print("Press Q to quit.")


# =========================
# Webcam loop
# =========================

while True:

    ret, frame = video_capture.read()

    if not ret:

        print("Could not read webcam frame!")
        break


    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # =========================
    # Detect faces
    # =========================

    face_locations = face_recognition.face_locations(
        rgb_frame
    )

    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations
    )


    # =========================
    # Process every face
    # =========================

    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        matches = face_recognition.compare_faces(
            known_face_encodings,
            face_encoding
        )

        name = "Unknown"


        # =========================
        # Find person's name
        # =========================

        for i, match in enumerate(matches):

            if match:

                name = known_face_names[i]

                break


        # =========================
        # Date and time
        # =========================

        current_time = time.time()

        now = datetime.now()

        date_string = now.strftime("%Y-%m-%d")

        time_string = now.strftime("%H:%M:%S")

        file_time = now.strftime("%Y%m%d_%H%M%S")


        # =========================
        # Known person
        # =========================

        if name != "Unknown":

            if (
                name not in last_saved
                or current_time - last_saved[name] >= 10
            ):

                photo_filename = (
                    f"{name}_{file_time}.jpg"
                )

                photo_path = os.path.join(
                    "history",
                    "known",
                    photo_filename
                )


                # Save photo

                cv2.imwrite(
                    photo_path,
                    frame
                )


                # Update count

                known_count += 1

                last_saved[name] = current_time


                # Save CSV record

                with open(
                    csv_file,
                    "a",
                    newline="",
                    encoding="utf-8"
                ) as file:

                    writer = csv.writer(file)

                    writer.writerow([
                        name,
                        "Known",
                        date_string,
                        time_string,
                        photo_path
                    ])


                print(
                    f"KNOWN: {name} | "
                    f"{date_string} {time_string}"
                )


        # =========================
        # Unknown person
        # =========================

        else:

            unknown_key = "Unknown"


            if (
                unknown_key not in last_saved
                or current_time - last_saved[unknown_key] >= 10
            ):

                photo_filename = (
                    f"Unknown_{file_time}.jpg"
                )

                photo_path = os.path.join(
                    "history",
                    "unknown",
                    photo_filename
                )


                # Save photo

                cv2.imwrite(
                    photo_path,
                    frame
                )


                # Update count

                unknown_count += 1

                last_saved[unknown_key] = current_time


                # Save CSV record

                with open(
                    csv_file,
                    "a",
                    newline="",
                    encoding="utf-8"
                ) as file:

                    writer = csv.writer(file)

                    writer.writerow([
                        "Unknown",
                        "Unknown",
                        date_string,
                        time_string,
                        photo_path
                    ])


                print(
                    f"UNKNOWN | "
                    f"{date_string} {time_string}"
                )


        # =========================
        # Draw face box
        # =========================

        top, right, bottom, left = face_location


        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )


        # =========================
        # Show name
        # =========================

        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


    # =========================
    # Show counters
    # =========================

    cv2.putText(
        frame,
        f"Known: {known_count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"Unknown: {unknown_count}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )


    # =========================
    # Show webcam
    # =========================

    cv2.imshow(
        "Face Recognition",
        frame
    )


    # =========================
    # Press Q to quit
    # =========================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================
# Close webcam
# =========================

video_capture.release()

cv2.destroyAllWindows()


print()
print("Session finished.")
print("Known detections:", known_count)
print("Unknown detections:", unknown_count)
print("History saved in:", csv_file)