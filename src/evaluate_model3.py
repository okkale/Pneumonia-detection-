from tensorflow.keras.models import load_model
from src.data_utils import get_data_generators, load_config
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

conf = load_config()
IMG = (conf['IMG_HEIGHT'], conf['IMG_WIDTH'])
BATCH = conf['BATCH_SIZE']

model = load_model(conf['MODEL_SAVE_PATH_3'])
_, _, test = get_data_generators(conf['TRAIN_DIR'], conf['VAL_DIR'], conf['TEST_DIR'], img_size=IMG, batch_size=BATCH)

preds = model.predict(test)
y_pred = np.argmax(preds, axis=1)
y_true = test.classes

print(classification_report(y_true, y_pred, target_names=['NORMAL', 'PNEUMONIA']))

cm = confusion_matrix(y_true, y_pred)
# Convert to percentage of total predictions (entire matrix sums to 100%)
cm_percent = cm.astype('float') / cm.sum() * 100

plt.figure(figsize=(8,6))
# Format annotations to show percentages with % sign
annot_labels = np.array([[f"{val:.1f}%" for val in row] for row in cm_percent])
sns.heatmap(cm_percent, annot=annot_labels, fmt='', cmap='Blues', 
            xticklabels=['NORMAL','PNEUMONIA'], yticklabels=['NORMAL','PNEUMONIA'],
            cbar_kws={'label': 'Percentage (%)'})
plt.xlabel('Predicted', fontsize=12, fontweight='bold')
plt.ylabel('Actual', fontsize=12, fontweight='bold')
plt.title('ResNet50 Confusion Matrix (% of Total)', fontsize=14, fontweight='bold')
os.makedirs(conf['RESULTS_DIR_resnet'], exist_ok=True)
plt.savefig(os.path.join(conf['RESULTS_DIR_resnet'], 'confusion_matrixResnet.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Saved confusion matrix to results/confusion_matrixResnet.png')
