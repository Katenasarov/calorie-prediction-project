
import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

class CalorieDataset(Dataset):
    def __init__(self, df, ingredients_map, config, transform=None):
        self.df = df
        self.ingredients_map = ingredients_map
        self.config = config
        self.transform = transform
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        dish_id = row['dish_id']

        # Загрузка изображения
        img_path = os.path.join("data/images", dish_id, "rgb.png")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Обработка ингредиентов
        ingredients_str = str(row['ingredients'])
        ingr_ids = []
        for part in ingredients_str.split(';'):
            part = part.strip()
            if part.startswith('ingr_'):
                num_str = part[5:]
                if num_str.isdigit():
                    ingr_ids.append(int(num_str))

        # Получае названия ингредиентов
        ingr_names = [self.ingredients_map.get(i, "unknown") for i in ingr_ids]
        text = " ".join(ingr_names)

        # Токенизация
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt"
        )

        # Числовые данные
        mass = torch.tensor(row['total_mass'], dtype=torch.float32)
        calories = torch.tensor(row['total_calories'], dtype=torch.float32)

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'image': image,
            'mass': mass,
            'calories': calories,
            'dish_id': dish_id
        }

def get_data_loaders(config, batch_size=4):
    # Загружаем ингредиенты
    ingr_df = pd.read_csv(config.INGREDIENTS_CSV, encoding='utf-8')
    ingr_df['id_clean'] = ingr_df['id'].astype(str).str.replace('ingr_', '', regex=False).astype(int)
    ingredients_map = dict(zip(ingr_df['id_clean'], ingr_df['ingr']))

    # Загружаем dish.csv
    df = pd.read_csv(config.DISH_CSV)
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'val'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Трансформеры
    dummy_model = timm.create_model(config.IMAGE_MODEL_NAME, pretrained=False)
    config_model = resolve_data_config({}, model=dummy_model)

    train_transform = create_transform(**config_model, is_training=True)
    val_transform = create_transform(**config_model, is_training=False)

    train_dataset = CalorieDataset(train_df, ingredients_map, config, transform=train_transform)
    val_dataset = CalorieDataset(val_df, ingredients_map, config, transform=val_transform)
    test_dataset = CalorieDataset(test_df, ingredients_map, config, transform=val_transform)

    # Даталоадеры
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader