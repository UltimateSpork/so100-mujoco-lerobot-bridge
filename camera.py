import cv2

def camera():

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
    else:
        print("Webcam accessed successfully!")

    ret, frame = cap.read()

    if ret:
        cv2.imshow("Captured Frame", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Error: Could not capture a frame.")

    cap.release()

def main():
    camera()


main()