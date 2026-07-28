import cv2
import mediapipe as mp

# MediaPipe 관련 설정
mp_face_mesh = mp.solutions.face_mesh

# 웹캠 연결
cap = cv2.VideoCapture(0)

# Face Mesh 모델 초기화
with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as face_mesh:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        # 이미지 전처리 및 특징점 검출
        image = cv2.flip(image, 1) # 좌우 반전 (거울 모드)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # 코 끝 좌표 (Index 4) 추출
                # landmark.x와 y는 0~1 사이의 상대값이므로 이미지 크기를 곱해줘야 함
                ih, iw, ic = image.shape
                nose_tip = face_landmarks.landmark[4]
                
                # 실제 화면상의 픽셀 좌표 계산
                cx, cy = int(nose_tip.x * iw), int(nose_tip.y * ih)

                # 루돌프 코 그리기 (빨간색 원)
                # cv2.circle(이미지, (중심좌표), 반지름, (B, G, R), 두께)
                cv2.circle(image, (cx, cy), 20, (0, 0, 255), cv2.FILLED)

        # 결과 화면 출력
        cv2.imshow('Rudolph Filter', image)

        # ESC 키로 종료
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
