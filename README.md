# Face Recognition System

A real-time Face Recognition system built with Python, OpenCV, and the `face_recognition` library.

## Features

* Real-time face detection using webcam
* Face recognition of known people
* Multiple known face recognition
* Unknown person detection
* Automatic photo capture for known and unknown faces
* Date and time recorded for each detection
* Automatic `history.csv` logging
* Known and unknown photos stored separately
* Detection count displayed on the webcam window

## Technologies Used

* Python
* OpenCV
* face_recognition
* dlib
* NumPy
* Pillow

## Project Structure

```text
Face_Recognition/
│
├── main.py
├── webcam.py
├── webcam_backup.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── history/
│   ├── known/
│   └── unknown/
│
└── known_faces/
    ├── Person1.jpg
    └── Person2.jpg
```

> `history/`, `history.csv`, and real people's images inside `known_faces/` are excluded from GitHub for privacy.

## Installation

Clone the repository and open the project folder.

Install the required packages:

```bash
pip install -r requirements.txt
```

## Add Known Faces

Place known person's images inside:

```text
known_faces/
```

For example:

```text
known_faces/
├── Rabbi.jpg
└── Rahim.jpg
```

The filename is used as the person's name.

For example:

```text
Rabbi.jpg
```

will be displayed as:

```text
Rabbi
```

## Test Face Recognition

Run:

```bash
python main.py
```

The program compares the test image with the known faces and identifies the person or reports an unknown person.

## Run Live Face Recognition

Start the webcam system with:

```bash
python webcam.py
```

The webcam will detect faces and display the recognized person's name.

Press:

```text
Q
```

to close the webcam.

## History System

When a known person is recognized, their captured image is saved in:

```text
history/known/
```

When an unknown person is detected, their captured image is saved in:

```text
history/unknown/
```

The system also automatically creates:

```text
history.csv
```

The CSV contains:

* Name
* Status
* Date
* Time
* Photo path

## Privacy

This project may capture face images. Do not upload real people's photos, recognition history, or other personal data to a public repository without appropriate permission.

The following are ignored by Git:

```text
history.csv
history/
known_faces/
```

## Future Improvements

* CCTV/IP camera support
* Face attendance system
* Better recognition accuracy
* Web-based dashboard
* Database integration
* Searchable attendance history
* Multi-camera support

## Author

Built as a Computer Vision and Face Recognition project using Python.
