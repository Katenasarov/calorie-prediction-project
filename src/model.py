import torch
import torch.nn as nn
from transformers import AutoModel
import timm 

class MultimodalCalorieModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Текстовая модель (BERT)
        self.text_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)
        
        # Загружаем EfficientNet
        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,           
            pretrained=True,                   
            features_only=False,
            num_classes=0                      
        )
        
        self.text_proj = nn.Linear(self.text_model.config.hidden_size, config.HIDDEN_DIM)
        self.image_proj = nn.Linear(config.IMAGE_FEATURES_DIM, config.HIDDEN_DIM)  # 1280 → HIDDEN_DIM
        
        self.fusion = nn.Linear(config.HIDDEN_DIM * 2, config.HIDDEN_DIM)
        self.dropout = nn.Dropout(0.1)
        self.regressor = nn.Linear(config.HIDDEN_DIM, 1)
        
    def forward(self, input_ids, attention_mask, image):
        # Обработка текста
        text_outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        text_embed = self.text_proj(text_features)
        
        # Обработка изображения
        image_features = self.image_model(image)  
        image_embed = self.image_proj(image_features)
        
        # Слияние и регрессия
        combined = torch.cat([text_embed, image_embed], dim=1)
        fused = self.fusion(combined)
        fused = self.dropout(fused)
        calories = self.regressor(fused).squeeze(-1)
        return calories