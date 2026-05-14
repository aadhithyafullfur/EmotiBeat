from deepface import DeepFace
import cv2

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    # Capture frame
    ret, frame = cap.read()

    if not ret:
        break

    try:
        # Detect emotion
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )

        # Get dominant emotion
        emotion = result[0]['dominant_emotion']

        # Display emotion
        cv2.putText(
            frame,
            f'Emotion: {emotion}',
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    except Exception as e:
        print(e)

    # Show webcam window
    cv2.imshow("EmotiBeat", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()