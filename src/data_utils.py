import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_config(path='config.json'):
    import json
    with open(path,'r') as f:
        return json.load(f)

def get_data_generators(train_dir, val_dir, test_dir,
                        img_size=(224,224), batch_size=36):
    # augmentation for training - using bilinear interpolation for speed
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=5,
        horizontal_flip=True,
        vertical_flip=False,
        zoom_range=0.1
    )
    val_test_gen = ImageDataGenerator(rescale=1./255)

    # Note: Keras 3 ImageDataGenerator runs efficiently with prefetching
    train = train_gen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size, 
        class_mode='binary', shuffle=True, interpolation='bilinear'
    )
    val = val_test_gen.flow_from_directory(
        val_dir, target_size=img_size, batch_size=batch_size, 
        class_mode='binary', shuffle=False, interpolation='bilinear'
    )
    test = val_test_gen.flow_from_directory(
        test_dir, target_size=img_size, batch_size=batch_size, 
        class_mode='binary', shuffle=False, interpolation='bilinear'
    )
    print(json.dumps(train.class_indices, indent=4))
    return train, val, test
