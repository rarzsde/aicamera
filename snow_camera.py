import cv2
import mediapipe as mp

# MediaPipe 유틸리티 로드 (그리기 도구, 페이스 메쉬 모델)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# 웹캠 객체 생성
cap = cv2.VideoCapture(0)

# Face Mesh 모델 초기화
# max_num_faces=1 : 1명의 얼굴만 인식 (속도 최적화)
with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as face_mesh:

    while cap.isOpened():
        success, image = cap.read()
        if not success: break

        # 1. 전처리: BGR 이미지를 RGB로 변환 (AI 모델 입력용)
        image.flags.writeable = False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 2. 추론: 얼굴 랜드마크 검출
        results = face_mesh.process(image)

        # 3. 후처리: 다시 BGR로 변환 (화면 출력용)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 4. 시각화: 검출된 랜드마크를 화면에 그리기
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

        # 결과 출력
        cv2.imshow('AI Snow Camera - Mesh Mode', image)
        
        # ESC 키를 누르면 종료
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()

