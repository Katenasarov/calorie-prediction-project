import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import re
import os
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchmetrics import MeanAbsoluteError

import sys
# добавляем путь к src
sys.path.append("src")
from src.model import MultimodalCalorieModel
from src.dataset import get_data_loaders 

def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)

def unfreeze_layers(model, pattern):
    """Размораживает слои по паттерну"""
    if not pattern:
        return
    compiled_pattern = re.compile(pattern)
    for name, param in model.named_parameters():
        if compiled_pattern.search(name):
            param.requires_grad = True
        else:
            param.requires_grad = False

def validate(model, val_loader, device, mae_metric):
    model.eval()
    mae_metric.reset()
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            image = batch['image'].to(device)
            calories = batch['calories'].to(device)
            
            predictions = model(input_ids, attention_mask, image)
            mae_metric.update(predictions, calories)
    
    return mae_metric.compute().item()

def train_model(config):
    set_seed(config.SEED)
    device = config.DEVICE
    print(f"Using device: {device}")

    # Модель, оптимизатор и даные
    model = MultimodalCalorieModel(config).to(device)
    unfreeze_layers(model.text_model, config.TEXT_MODEL_UNFREEZE)
    unfreeze_layers(model.image_model, config.IMAGE_MODEL_UNFREEZE)

    optimizer = optim.AdamW([
        {'params': model.text_model.parameters(), 'lr': config.TEXT_LR},
        {'params': model.image_model.parameters(), 'lr': config.IMAGE_LR},
        {'params': list(model.text_proj.parameters()) + 
                  list(model.image_proj.parameters()) + 
                  list(model.fusion.parameters()) + 
                  list(model.regressor.parameters()), 'lr': config.HEAD_LR}
    ], weight_decay=config.WEIGHT_DECAY)

    criterion = nn.MSELoss()
    mae_metric = MeanAbsoluteError().to(device)
    train_loader, val_loader, test_loader = get_data_loaders(config, config.BATCH_SIZE)

    # Переменные
    start_epoch = 0
    best_mae = float('inf')
    train_losses = []
    val_maes = []

    # Загрузка чекпоинта
    if os.path.exists(config.CHECKPOINT_PATH):
        print(f"Загружаю чекпоинт: {config.CHECKPOINT_PATH}")
        checkpoint = torch.load(config.CHECKPOINT_PATH, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_mae = checkpoint['best_mae']
        train_losses = checkpoint['train_losses']
        val_maes = checkpoint['val_maes']
        print(f"Продолжаю с эпохи {start_epoch}, лучший Val MAE: {best_mae:.2f}")
    else:
        print("Начинаю обучение с нуля")

    print("Начинаю обучение...")

    for epoch in range(start_epoch, config.EPOCHS):
        # Обучение
        model.train()
        total_loss = 0
        mae_metric.reset()

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS} - Train", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            image = batch['image'].to(device)
            calories = batch['calories'].to(device)

            optimizer.zero_grad()
            pred = model(input_ids, attention_mask, image)
            loss = criterion(pred, calories)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            mae_metric.update(pred, calories)

        avg_loss = total_loss / len(train_loader)
        train_mae = mae_metric.compute().item()
        train_losses.append(avg_loss)

        # Валидация
        val_mae = validate(model, val_loader, device, mae_metric)
        val_maes.append(val_mae)

        print(f"Epoch {epoch+1}/{config.EPOCHS}")
        print(f"Train Loss: {avg_loss:.4f} | Train MAE: {train_mae:.2f}")
        print(f"Val MAE: {val_mae:.2f}")
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), config.SAVE_PATH)
            print(f"Новая лучшая модель! MAE = {best_mae:.2f}")

        # Сохранение чекпоинта
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'best_mae': best_mae,
            'train_losses': train_losses,
            'val_maes': val_maes
        }, config.CHECKPOINT_PATH)
        print(f"Чекпоинт сохранён\n")

    # Графики
    print(f"Обучение завершено. Лучший Val MAE: {best_mae:.2f}")
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, marker="o", label="Train Loss")
    plt.title("Train Loss по эпохам")
    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_maes, marker="s", color="orange", label="Val MAE")
    plt.title("Val MAE по эпохам")
    plt.xlabel("Эпоха")
    plt.ylabel("MAE")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()

    print(f"Обучено эпох: {len(train_losses)}")
    print(f"Лучший Val MAE: {best_mae:.2f}")
    print(f"Модель: {config.SAVE_PATH}")
    print(f"Чекпоинт: {config.CHECKPOINT_PATH}")

    return model, train_losses, val_maes, best_mae