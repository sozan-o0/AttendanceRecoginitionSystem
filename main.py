import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime

# Step 1: Load known faces
known_faces = []
known_names = []

# Load images from the 'images' folder
images_folder = "images"
if not os.listdir(images_folder):
    print("Error: The 'images' folder is empty. Add images of people to recognize.")
    exit()

for filename in os.listdir(images_folder):
    image = face_recognition.load_image_file(os.path.join(images_folder, filename))
    encodings = face_recognition.face_encodings(image)
    if encodings:  # Check if at least one face is found
        encoding = encodings[0]
        known_faces.append(encoding)
        known_names.append(os.path.splitext(filename)[0])
    else:
        print(f"No face found in {filename}. Skipping this image.")

# Step 2: Initialize webcam
video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    print("Error: Could not access webcam.")
    exit()

# Step 3: Create or load attendance CSV
attendance_file = "attendance.csv"
if not os.path.exists(attendance_file):
    with open(attendance_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Name", "Status", "Time"])

# Function to mark attendance
marked_names = set()  # To track names that have already been marked

def mark_attendance(name, status="Present"):
    if name not in marked_names:
        with open(attendance_file, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([name, status, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        marked_names.add(name)  # Add the name to the set

# Step 4: Real-time face recognition
try:
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        # Convert frame to RGB (face_recognition uses RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            # Compare with known faces
            matches = face_recognition.compare_faces(known_faces, face_encoding)
            name = "Unknown"

            # Use the known face with the smallest distance
            face_distances = face_recognition.face_distance(known_faces, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_names[best_match_index]
                mark_attendance(name, "Present")  # Mark as present

            # Draw rectangle and label
            top, right, bottom, left = face_location
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Display the frame
        cv2.imshow("Attendance System", frame)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    # Step 5: Identify missing persons
    missing_names = [name for name in known_names if name not in marked_names]
    if missing_names:
        print("Missing persons:")
        for name in missing_names:
            print(f"- {name}")
            mark_attendance(name, "Absent")  # Mark as absent
    else:
        print("All persons are present.")

    # Release resources
    video_capture.release()
    cv2.destroyAllWindows()