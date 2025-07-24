import cv2
import dlib
import numpy as np
import argparse
import os
from datetime import datetime

class FaceDetector:
    def __init__(self):
        # Khởi tạo bộ phát hiện khuôn mặt của dlib
        self.face_detector = dlib.get_frontal_face_detector()
        
        # Khởi tạo bộ phát hiện khuôn mặt của OpenCV
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Thư mục để lưu kết quả
        self.output_dir = "detected_faces"
        
        # Tạo thư mục nếu chưa tồn tại
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def detect_faces_dlib(self, image):
        """Phát hiện khuôn mặt trong ảnh sử dụng dlib"""
        # Chuyển ảnh sang ảnh xám
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Phát hiện khuôn mặt
        faces = self.face_detector(gray)
        
        # Chuyển đổi sang định dạng (x, y, w, h)
        face_rects = []
        for face in faces:
            x = face.left()
            y = face.top()
            w = face.right() - x
            h = face.bottom() - y
            face_rects.append((x, y, w, h))
        
        return face_rects
    
    def detect_faces_opencv(self, image):
        """Phát hiện khuôn mặt trong ảnh sử dụng OpenCV"""
        # Chuyển ảnh sang ảnh xám
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Phát hiện khuôn mặt
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        return faces
    
    def process_image(self, image_path, method="dlib"):
        """Xử lý ảnh và phát hiện khuôn mặt"""
        # Đọc ảnh
        image = cv2.imread(image_path)
        if image is None:
            print(f"Không thể đọc ảnh: {image_path}")
            return
        
        # Tạo bản sao để vẽ
        display_image = image.copy()
        
        # Phát hiện khuôn mặt
        if method == "dlib":
            faces = self.detect_faces_dlib(image)
        else:
            faces = self.detect_faces_opencv(image)
        
        # Đếm số khuôn mặt
        face_count = len(faces)
        print(f"Phát hiện {face_count} khuôn mặt trong ảnh {image_path}")
        
        # Vẽ hình chữ nhật xung quanh khuôn mặt
        for (x, y, w, h) in faces:
            cv2.rectangle(display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Thêm vùng an toàn để tránh cắt quá mép ảnh
            x_safe = max(0, x - 10)
            y_safe = max(0, y - 10)
            w_safe = min(image.shape[1] - x_safe, w + 20)
            h_safe = min(image.shape[0] - y_safe, h + 20)
            
            # Cắt khuôn mặt từ ảnh gốc
            face_img = image[y_safe:y_safe+h_safe, x_safe:x_safe+w_safe]
            
            # Lưu khuôn mặt
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"{self.output_dir}/face_{timestamp}_{x}_{y}.jpg"
            cv2.imwrite(output_filename, face_img)
        
        # Thêm thông tin về số khuôn mặt
        text = f"Detected: {face_count} faces"
        cv2.putText(display_image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Lưu ảnh kết quả
        base_filename = os.path.basename(image_path)
        output_path = f"{self.output_dir}/detected_{base_filename}"
        cv2.imwrite(output_path, display_image)
        
        return display_image, face_count, output_path
    
    def process_video(self, video_path, method="dlib", save_frames=False):
        """Xử lý video và phát hiện khuôn mặt"""
        # Mở video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Không thể mở video: {video_path}")
            return
        
        # Lấy thông tin về video
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Tạo file video kết quả
        output_video_path = f"{self.output_dir}/detected_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        frame_count = 0
        face_counts = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Xử lý cứ 5 frame một lần để tăng tốc độ
            if frame_count % 5 == 0:
                # Phát hiện khuôn mặt
                if method == "dlib":
                    faces = self.detect_faces_dlib(frame)
                else:
                    faces = self.detect_faces_opencv(frame)
                
                # Đếm số khuôn mặt
                face_count = len(faces)
                face_counts.append(face_count)
                
                # Vẽ hình chữ nhật xung quanh khuôn mặt
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    # Lưu khung hình có khuôn mặt
                    if save_frames and face_count > 0:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_filename = f"{self.output_dir}/video_frame_{timestamp}_{frame_count}.jpg"
                        cv2.imwrite(output_filename, frame)
                
                # Thêm thông tin về số khuôn mặt
                text = f"Detected: {face_count} faces"
                cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Ghi frame vào video kết quả
            out.write(frame)
            
            # Hiển thị frame
            cv2.imshow('Face Detection', frame)
            
            # Thoát nếu nhấn 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
        
        # Giải phóng tài nguyên
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Tính toán thống kê
        avg_faces = sum(face_counts) / len(face_counts) if face_counts else 0
        max_faces = max(face_counts) if face_counts else 0
        
        print(f"Hoàn thành xử lý video {video_path}")
        print(f"Số frame đã xử lý: {frame_count}")
        print(f"Trung bình số khuôn mặt/frame: {avg_faces:.2f}")
        print(f"Số khuôn mặt tối đa trong một frame: {max_faces}")
        
        return output_video_path, avg_faces, max_faces

def main():
    parser = argparse.ArgumentParser(description='Phát hiện khuôn mặt trong ảnh hoặc video')
    parser.add_argument('input', help='Đường dẫn đến ảnh hoặc video')
    parser.add_argument('--method', choices=['dlib', 'opencv'], default='dlib',
                        help='Phương pháp phát hiện khuôn mặt (mặc định: dlib)')
    parser.add_argument('--save-frames', action='store_true',
                        help='Lưu các frame có khuôn mặt khi xử lý video')
    
    args = parser.parse_args()
    
    # Khởi tạo bộ phát hiện khuôn mặt
    detector = FaceDetector()
    
    # Kiểm tra đầu vào là ảnh hay video
    if args.input.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        # Xử lý ảnh
        result_image, face_count, output_path = detector.process_image(args.input, args.method)
        print(f"Đã lưu ảnh kết quả tại: {output_path}")
        
        # Hiển thị ảnh kết quả
        cv2.imshow('Detected Faces', result_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    elif args.input.lower().endswith(('.mp4', '.avi', '.mov')):
        # Xử lý video
        output_video, avg_faces, max_faces = detector.process_video(args.input, args.method, args.save_frames)
        print(f"Đã lưu video kết quả tại: {output_video}")
    
    else:
        print("Định dạng file không được hỗ trợ. Hỗ trợ: .jpg, .jpeg, .png, .bmp, .mp4, .avi, .mov")

if __name__ == "__main__":
    main()
cv2.destroyAllWindows()
