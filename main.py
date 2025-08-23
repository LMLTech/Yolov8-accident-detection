import cv2
import os
from ultralytics import YOLO
import time
import requests

# 1. Khởi tạo mô hình YOLO
model = YOLO('best.pt')

# 2. Định nghĩa đường dẫn đến video đầu vào và thư mục lưu ảnh
video_path = 'video_test_1.mp4'
output_dir = 'outputs/ACCIDENT_images'

# Tạo thư mục đầu ra nếu chưa tồn tại
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Đã tạo thư mục: {output_dir}")

# 3. Mở video
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Lỗi: Không thể mở video tại đường dẫn {video_path}")
    exit()

frame_count = 0
accident_detected = False  # Cờ để kiểm tra lần đầu phát hiện ACCIDENT
save_time = 0  # Thời gian dự kiến lưu ảnh sau 5 giây
saved_image = False  # Cờ để đảm bảo chỉ lưu 1 ảnh

print("Bắt đầu xử lý video...")

# 4. Lặp qua từng frame của video
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # 5. Dự đoán trên mỗi frame bằng mô hình YOLO
    results = model.predict(source=frame, stream=True)

    # 6. Xử lý kết quả dự đoán
    for r in results:
        names = r.names
        
        # Duyệt qua từng đối tượng phát hiện trong frame
        for box in r.boxes:
            cls = int(box.cls[0])
            name = names[cls]
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            confidence = float(box.conf[0])
            
            # 7. Đặt màu sắc dựa trên tên lớp
            color = (0, 255, 0)  # Mặc định màu xanh lá cây
            if name == 'ACCIDENT':
                color = (0, 0, 255)  # Màu đỏ cho ACCIDENT
            
            # 8. Vẽ hộp bao và nhãn
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f'{name} {confidence:.2f}'
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # 9. Kích hoạt logic khi phát hiện ACCIDENT lần đầu
            if name == 'ACCIDENT' and not accident_detected:
                accident_detected = True
                save_time = time.time() + 5  # Đặt thời gian lưu sau 5 giây
                print(f"Phát hiện ACCIDENT tại frame {frame_count}. Sẽ lưu và gửi sau 5 giây.")

    # 10. Kiểm tra và lưu ảnh sau 5 giây, rồi gửi đến backend
    if accident_detected and time.time() >= save_time and not saved_image:
        filename = f"accident_frame_{frame_count:06d}.jpg"
        filepath = os.path.join(output_dir, filename)
        cv2.imwrite(filepath, frame)
        print(f"Đã lưu ảnh: {filepath}")
        saved_image = True  # Đảm bảo chỉ lưu 1 lần

        # 11. Gửi dữ liệu đến backend web qua API
        try:
            # Dữ liệu gửi: hình ảnh, tọa độ bất kỳ, ghi chú từ AI
            data = {
                'name': f'AI_Detection_{frame_count}',  # Mã định danh từ AI
                'location': '10.80136, 106.71151',  # ví dụ tự cho tọa độ mặc định
                'description': f'Hệ Thống AI phát hiện tai nạn tại frame {frame_count} với độ tin cậy {confidence:.2f}',  # Ghi chú chi tiết
                'severity': 'Nghiêm trọng'  # Mức độ mặc định
            }
            files = {'image': open(filepath, 'rb')}  # Gửi file ảnh

            response = requests.post('http://127.0.0.1:8000/report', data=data, files=files)
            if response.status_code == 200:
                print("Đã gửi báo cáo từ AI đến backend thành công!")
            else:
                print(f"Lỗi gửi báo cáo: {response.status_code} - {response.text}")
        except Exception as e:
            print(f"Lỗi khi gửi đến backend: {e}")

    # 12. Hiển thị frame lên màn hình (tùy chọn)
    cv2.imshow('Detections', frame)
    
    # 13. Thoát khi nhấn 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 14. Giải phóng tài nguyên
cap.release()
cv2.destroyAllWindows()
print("Hoàn tất xử lý video.")