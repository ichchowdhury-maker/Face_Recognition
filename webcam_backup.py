import cv2
import face_recognition
import os


# =========================
# 1. Load known faces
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
# 2. Start webcam
# =========================

video_capture = cv2.VideoCapture(0)


if not video_capture.isOpened():
    print("Could not open webcam!")
    exit()


print("Webcam started!")
print("Press Q to quit.")


# =========================
# 3. Read webcam frames
# =========================

while True:

    ret, frame = video_capture.read()

    if not ret:
        print("Could not read webcam frame!")
        break


    # OpenCV uses BGR
    # face_recognition uses RGB

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # =========================
    # 4. Detect faces
    # =========================

    face_locations = face_recognition.face_locations(
        rgb_frame
    )

    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations
    )


    # =========================
    # 5. Recognize faces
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


        for i, match in enumerate(matches):

            if match:

                name = known_face_names[i]

                break


        # =========================
        # 6. Draw box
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
        # 7. Show name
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
    # 8. Show webcam
    # =========================

    cv2.imshow(
        "Face Recognition",
        frame
    )


    # Press Q to quit

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================
# 9. Close webcam
# =========================

video_capture.release()

cv2.destroyAllWindows()