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
# 2. Load test image
# =========================

test_image = face_recognition.load_image_file("rahim_test.jpg")

test_encodings = face_recognition.face_encodings(test_image)


if len(test_encodings) == 0:
    print("No face found in rahim_test.jpg!")
    exit()


# =========================
# 3. Compare with all known faces
# =========================

test_face_encoding = test_encodings[0]

matches = face_recognition.compare_faces(
    known_face_encodings,
    test_face_encoding
)


# =========================
# 4. Show result
# =========================

found = False

for i, match in enumerate(matches):

    if match:
        print("Recognized person:", known_face_names[i])
        found = True
        break


if not found:
    print("Unknown person")