import cv2
import numpy as np
import csv
import os
import matplotlib.pyplot as plt
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

data_dir = os.path.join(BASE_DIR, "data")
output_dir = os.path.join(BASE_DIR, "outputs")
report_dir = os.path.join(BASE_DIR, "report_images")

os.makedirs(output_dir, exist_ok=True)
os.makedirs(report_dir, exist_ok=True)

video_path = os.path.join(data_dir, "volleyball.mp4")
output_video_path = os.path.join(output_dir, "segmentation_output.mp4")
csv_path = os.path.join(output_dir, "movement_report.csv")
linear_csv_path = os.path.join(output_dir, "linear_algebra_report.csv")
graph_path = os.path.join(report_dir, "movement_graph.png")

model = YOLO("yolov8n-seg.pt")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Video açılamadı! data klasöründe volleyball.mp4 olmalı.")

original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 1:
    fps = 25

width, height = 854, 480
display_width, display_height = 1100, 620

scale_x = width / original_width if original_width != 0 else 1
scale_y = height / original_height if original_height != 0 else 1

scaling_matrix = np.array([
    [scale_x, 0],
    [0, scale_y]
])

video_writer = cv2.VideoWriter(
    output_video_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

previous_positions = {}
total_distances = {}
linear_records = []

frame_number = 0
processed_frame_number = 0
saved_images = 0
speed_factor = 5

window_name = "Voleybol Oyuncu Segmentasyonu ve Lineer Cebir Tabanli Hareket Analizi"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, display_width, display_height)

print("Lineer cebir ölçekleme matrisi:")
print(scaling_matrix)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    if frame_number % speed_factor != 0:
        continue

    processed_frame_number += 1

    frame = cv2.resize(frame, (width, height))

    results = model.track(
        frame,
        classes=[0],
        persist=True,
        conf=0.35,
        verbose=False
    )

    result = results[0]
    output_frame = frame.copy()

    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()

        for mask in masks:
            mask = cv2.resize(mask, (width, height))
            mask = (mask > 0.5).astype(np.uint8)

            mask_color = np.zeros_like(frame)
            mask_color[:, :, 1] = 255

            blended = cv2.addWeighted(output_frame, 0.75, mask_color, 0.25, 0)

            output_frame = np.where(
                mask[:, :, None] == 1,
                blended,
                output_frame
            )

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(
                output_frame,
                contours,
                -1,
                (0, 255, 0),
                1
            )

    if result.boxes.id is not None:
        ids = result.boxes.id.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            current_vector = np.array([center_x, center_y])

            cv2.circle(
                output_frame,
                (center_x, center_y),
                3,
                (0, 0, 255),
                -1
            )

            if track_id not in previous_positions:
                previous_positions[track_id] = current_vector
                total_distances[track_id] = 0
            else:
                previous_vector = previous_positions[track_id]

                displacement_vector = current_vector - previous_vector

                distance = np.linalg.norm(displacement_vector)

                total_distances[track_id] += distance
                previous_positions[track_id] = current_vector

                cv2.arrowedLine(
                    output_frame,
                    tuple(previous_vector.astype(int)),
                    tuple(current_vector.astype(int)),
                    (0, 0, 255),
                    1,
                    tipLength=0.25
                )

                linear_records.append([
                    processed_frame_number,
                    track_id,
                    int(previous_vector[0]),
                    int(previous_vector[1]),
                    int(current_vector[0]),
                    int(current_vector[1]),
                    int(displacement_vector[0]),
                    int(displacement_vector[1]),
                    round(distance, 2)
                ])

    if processed_frame_number % 50 == 0 and saved_images < 5:
        image_path = os.path.join(
            report_dir,
            f"segmentation_frame_{saved_images + 1}.png"
        )
        cv2.imwrite(image_path, output_frame)
        saved_images += 1

    video_writer.write(output_frame)
    cv2.imshow(window_name, output_frame)

    if processed_frame_number % 30 == 0:
        print(f"{processed_frame_number} işlenmiş frame gösterildi...")

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
video_writer.release()
cv2.destroyAllWindows()

if total_distances:
    sorted_distances = sorted(
        total_distances.items(),
        key=lambda x: x[1],
        reverse=True
    )

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(["Oyuncu ID", "Toplam Hareket Piksel"])

        for player_id, distance in sorted_distances:
            csv_writer.writerow([player_id, round(distance, 2)])

    with open(linear_csv_path, "w", newline="", encoding="utf-8") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow([
            "Frame",
            "Oyuncu ID",
            "Onceki X",
            "Onceki Y",
            "Yeni X",
            "Yeni Y",
            "Yer Degistirme X",
            "Yer Degistirme Y",
            "Oklid Normu"
        ])

        for record in linear_records:
            csv_writer.writerow(record)

    player_ids = [str(player_id) for player_id, _ in sorted_distances]
    distances = [distance for _, distance in sorted_distances]

    plt.figure(figsize=(10, 5))
    plt.bar(player_ids, distances)
    plt.title("Oyuncularin Toplam Hareket Miktari")
    plt.xlabel("Oyuncu ID")
    plt.ylabel("Toplam Hareket - Oklid Normu")
    plt.tight_layout()
    plt.savefig(graph_path, dpi=300)
    plt.close()

    print("\n--- Hareket Analizi Sonuçları ---")
    for player_id, distance in sorted_distances:
        print(f"Oyuncu ID {player_id}: {distance:.2f} piksel")

    print("\nEn aktif oyuncu:")
    print(f"Oyuncu ID {sorted_distances[0][0]}")
    print(f"Toplam hareket: {sorted_distances[0][1]:.2f} piksel")

    print("\nKaydedilen dosyalar:")
    print("Video:", output_video_path)
    print("Hareket CSV:", csv_path)
    print("Lineer Cebir CSV:", linear_csv_path)
    print("Grafik:", graph_path)
    print("Görseller:", report_dir)

else:
    print("Hareket analizi için takip verisi bulunamadı.")