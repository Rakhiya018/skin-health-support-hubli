"""
Train and evaluate the Skin Health Support image classifier.
Expected structure:
  skin-disease-datasaet/train_set/<8 existing class folders>/
  skin-disease-datasaet/test_set/<same 8 class folders>/
  training_data/train/Healthy_Skin/       (optional, genuine reviewed images)
  training_data/test/Healthy_Skin/        (required for a nine-class test)

The supplied test_set is kept independent. Do not move test images into training.
"""
from pathlib import Path
import json, re, shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
OLD=ROOT/"skin-disease-datasaet"
TRAIN_DIR=OLD/"train_set"
TEST_DIR=OLD/"test_set"
HEALTHY_TRAIN=ROOT/"training_data"/"train"/"Healthy_Skin"
HEALTHY_TEST=ROOT/"training_data"/"test"/"Healthy_Skin"
IMG=(224,224); BATCH=24; SEED=42; EPOCHS=12
VALID={".jpg",".jpeg",".png",".webp"}

def canonical(name):
    n=name.lower()
    if "cellulitis" in n: return "Cellulitis"
    if "impetigo" in n: return "Impetigo"
    if "athlete" in n or "athletes" in n: return "Athlete's Foot"
    if "nail" in n and "fungus" in n: return "Nail Fungus"
    if "ringworm" in n: return "Ringworm"
    if "larva" in n: return "Cutaneous Larva Migrans"
    if "chickenpox" in n: return "Chickenpox"
    if "shingles" in n: return "Shingles"
    if "healthy" in n: return "Healthy Skin"
    raise ValueError(f"Unrecognized class folder: {name}")

def validate_folder(folder):
    if not folder.exists(): return []
    paths=[]
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in VALID:
            try:
                from PIL import Image
                with Image.open(p) as im: im.verify()
                paths.append(p)
            except Exception: print(f"Skipping invalid image: {p}")
    return paths

def collect(split):
    root=TRAIN_DIR if split=="train" else TEST_DIR
    mapping={}
    if not root.exists(): raise SystemExit(f"Missing dataset directory: {root}")
    for folder in sorted(root.iterdir()):
        if folder.is_dir():
            label=canonical(folder.name)
            mapping[label]=validate_folder(folder)
    healthy=HEALTHY_TRAIN if split=="train" else HEALTHY_TEST
    if healthy.exists() and validate_folder(healthy): mapping["Healthy Skin"]=validate_folder(healthy)
    return mapping

def dataset_from(mapping, class_names, training):
    paths=[]; labels=[]
    for idx,name in enumerate(class_names):
        for p in mapping.get(name,[]):
            paths.append(str(p)); labels.append(idx)
    if not paths: raise SystemExit("No usable images found for this split.")
    ds=tf.data.Dataset.from_tensor_slices((paths,labels))
    def load(path,label):
        raw=tf.io.read_file(path)
        image=tf.io.decode_image(raw,channels=3,expand_animations=False)
        image.set_shape([None,None,3])
        image=tf.image.resize(image,IMG)
        return tf.cast(image,tf.float32)/255.0, label
    ds=ds.map(load,num_parallel_calls=tf.data.AUTOTUNE)
    if training: ds=ds.shuffle(len(paths),seed=SEED)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE),np.asarray(labels)

def main():
    tf.keras.utils.set_random_seed(SEED)
    train_map=collect("train"); test_map=collect("test")
    classes=sorted(train_map)
    if len(classes)<2: raise SystemExit("At least two class folders with valid images are required.")
    if "Healthy Skin" in classes and not test_map.get("Healthy Skin"):
        raise SystemExit("Healthy Skin training images exist but no independent training_data/test/Healthy_Skin images were found. Add an independent healthy test set or remove healthy training images.")
    missing=[c for c in classes if not test_map.get(c)]
    if missing: raise SystemExit("Independent test images missing for: "+", ".join(missing))
    # Hold out validation data only from training folders; independent test remains untouched.
    train_paths=[]; train_labels=[]; val_paths=[]; val_labels=[]
    for idx,name in enumerate(classes):
        files=train_map.get(name,[])
        if len(files)<5: raise SystemExit(f"At least 5 images are required in training class {name}.")
        rng=np.random.default_rng(SEED+idx); order=rng.permutation(len(files))
        nval=max(1,int(round(len(files)*.2)))
        for j in order[nval:]: train_paths.append(str(files[j])); train_labels.append(idx)
        for j in order[:nval]: val_paths.append(str(files[j])); val_labels.append(idx)
    def from_pairs(paths,labels,augment=False):
        ds=tf.data.Dataset.from_tensor_slices((paths,labels))
        def load(path,label):
            image=tf.io.decode_image(tf.io.read_file(path),channels=3,expand_animations=False)
            image.set_shape([None,None,3]); image=tf.image.resize(image,IMG)
            return tf.cast(image,tf.float32)/255.,label
        ds=ds.map(load,num_parallel_calls=tf.data.AUTOTUNE)
        if augment: ds=ds.shuffle(len(paths),seed=SEED)
        return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
    train_ds=from_pairs(train_paths,train_labels,True); val_ds=from_pairs(val_paths,val_labels)
    test_paths=[]; test_labels=[]
    for idx,name in enumerate(classes):
        for p in test_map[name]: test_paths.append(str(p)); test_labels.append(idx)
    test_ds=from_pairs(test_paths,test_labels)
    aug=tf.keras.Sequential([layers.RandomFlip("horizontal"),layers.RandomRotation(.08),layers.RandomZoom(.10)])
    backbone=tf.keras.applications.MobileNetV2(input_shape=(*IMG,3),include_top=False,weights="imagenet")
    backbone.trainable=False
    inp=layers.Input((*IMG,3)); x=aug(inp); x=tf.keras.applications.mobilenet_v2.preprocess_input(x*255.)
    x=backbone(x,training=False); x=layers.GlobalAveragePooling2D()(x); x=layers.Dropout(.3)(x)
    out=layers.Dense(len(classes),activation="softmax")(x)
    model=tf.keras.Model(inp,out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    history=model.fit(train_ds,validation_data=val_ds,epochs=EPOCHS,callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True,monitor="val_loss")])
    model.save(ROOT/"skin_disease_model_9class.keras")
    (ROOT/"class_names.json").write_text(json.dumps(classes,indent=2))
    y_true=np.asarray(test_labels); probs=model.predict(test_ds,verbose=0); y_pred=np.argmax(probs,axis=1)
    report=classification_report(y_true,y_pred,target_names=classes,output_dict=True,zero_division=0)
    precision,recall,f1,_=precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)
    results={"test_accuracy":float(accuracy_score(y_true,y_pred)),"weighted_precision":float(precision),
             "weighted_recall":float(recall),"weighted_f1":float(f1),"classification_report":report,
             "classes":classes,"test_images":len(y_true)}
    (ROOT/"evaluation_results.json").write_text(json.dumps(results,indent=2))
    (ROOT/"training_history.json").write_text(json.dumps({k:[float(v) for v in vals] for k,vals in history.history.items()},indent=2))
    cm=confusion_matrix(y_true,y_pred)
    plt.figure(figsize=(10,8)); plt.imshow(cm,cmap="Blues"); plt.title("Independent test confusion matrix")
    plt.xticks(range(len(classes)),classes,rotation=45,ha="right"); plt.yticks(range(len(classes)),classes)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.savefig(ROOT/"confusion_matrix.png",dpi=160); plt.close()
    for key,title,outfile in [("accuracy","Training and validation accuracy","accuracy.png"),("loss","Training and validation loss","loss.png")]:
        plt.figure(); plt.plot(history.history[key],label="Training")
        plt.plot(history.history["val_"+key],label="Validation"); plt.title(title); plt.xlabel("Epoch"); plt.legend()
        plt.tight_layout(); plt.savefig(ROOT/outfile,dpi=160); plt.close()
    print(json.dumps({k:v for k,v in results.items() if k!="classification_report"},indent=2))
    print("Saved model, class labels, independent-test evaluation and plots.")

if __name__=="__main__": main()
