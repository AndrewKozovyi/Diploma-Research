import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "CNN", "overnight_testing"))
import exp12_dino_sweep as e12

# ==============================================================================
# Найкраща модель: DINOv2 ViT-B/14, розморожені останні 8 блоків (конфігурація v2b_u8), сід 0
# ==============================================================================
CONFIG = "v2b_u8"
WEIGHTS_PATH = r"D:\projects\Diploma\CNN\results_yolo\model_compare\sweep\v2b_u8_s0\weights\best.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    cfg = e12.cfg(CONFIG)
    model = e12.Classifier(cfg)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    return model.to(DEVICE).eval(), e12.transforms(cfg["res"])[1]


@torch.no_grad()
def predict_image(model, transform, image_path):
    if not os.path.exists(image_path):
        print(f"[Помилка] Файл не знайдено: {image_path}")
        return

    x = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(x), 1)[0].cpu()
    top5_confs, top5_indices = probs.topk(5)

    print("\n" + "=" * 50)
    print(f"Файл: {os.path.basename(image_path)}")
    print(f"Результат: {e12.e9.CLASSES[top5_indices[0]]} (Впевненість: {top5_confs[0] * 100:.2f}%)")
    print("-" * 50)
    print("Топ-5 варіантів за версією моделі:")
    for rank, (idx, conf) in enumerate(zip(top5_indices.tolist(), top5_confs.tolist()), start=1):
        percentage = conf * 100
        bar_length = int(percentage / 5)
        bar = "#" * bar_length + "." * (20 - bar_length)
        print(f"  {rank}. {e12.e9.CLASSES[idx]:<15} [{bar}] {percentage:.2f}%")
    print("=" * 50 + "\n")


def main():
    print("--- Завантаження моделі DINOv2 для класифікації динозаврів ---")
    if not os.path.exists(WEIGHTS_PATH):
        print(f"[Критична помилка] Ваги не знайдено за шляхом:\n{WEIGHTS_PATH}")
        return

    model, transform = load_model()
    print(f"Модель успішно завантажена ({DEVICE}) та готова до роботи!")
    print(f"Доступні класи ({len(e12.e9.CLASSES)}): {', '.join(e12.e9.CLASSES)}\n")

    while True:
        user_input = input("Введи шлях до фото (або 'q' для виходу): ").strip().strip('"').strip("'")

        if user_input.lower() in ['q', 'quit', 'exit', 'вихід']:
            print("Роботу програми завершено.")
            break

        if not user_input:
            continue

        predict_image(model, transform, user_input)


if __name__ == '__main__':
    main()
