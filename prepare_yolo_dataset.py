import cv2
import os
import random

def create_yolo_dataset_structure(base_dir='yolo_dataset'):
    """Tạo cấu trúc thư mục chuẩn cho YOLOv8."""
    dirs = [
        os.path.join(base_dir, 'images', 'train'),
        os.path.join(base_dir, 'images', 'val'),
        os.path.join(base_dir, 'labels', 'train'),
        os.path.join(base_dir, 'labels', 'val')
    ]
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Đã tạo thư mục: {dir_path}")

def extract_frames_to_yolo_dataset(video_path, base_dir='yolo_dataset', frame_skip=5, train_ratio=0.8):
    """Trích xuất khung hình từ video và phân loại vào thư mục train/val."""
    create_yolo_dataset_structure(base_dir)

    if not os.path.exists(video_path):
        print(f"Lỗi: Không tìm thấy tệp video tại đường dẫn: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video. Vui lòng kiểm tra đường dẫn hoặc codec.")
        return

    frame_count = 0
    saved_count = 0
    print(f"Bắt đầu trích xuất khung hình từ video: {video_path}")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % frame_skip == 0:
            is_train = random.random() < train_ratio
            if is_train:
                save_dir = os.path.join(base_dir, 'images', 'train')
            else:
                save_dir = os.path.join(base_dir, 'images', 'val')

            filename = f"frame_{frame_count:06d}.jpg"
            filepath = os.path.join(save_dir, filename)

            cv2.imwrite(filepath, frame)
            saved_count += 1
            if saved_count % 100 == 0:
                print(f"Đã lưu {saved_count} ảnh vào các thư mục.")

        frame_count += 1

    cap.release()
    print("-" * 30)
    print(f"Hoàn thành trích xuất! Đã lưu tổng cộng {saved_count} ảnh.")
    print("Bây giờ bạn có thể dùng LabelImg để gán nhãn cho các ảnh này.")

if __name__ == "__main__":
    video_source = "input_video.mp4" 
    base_directory = "yolo_dataset"
    skip_frames = 5
    train_split_ratio = 0.8
      
    extract_frames_to_yolo_dataset(video_source, base_directory, skip_frames, train_split_ratio)