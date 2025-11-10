# 🧬 Système de Reconnaissance Faciale – Projet de Biométrie Médicale

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Keras](https://img.shields.io/badge/Keras-Siamese%20Network-red.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-93%25-success.svg)

## 🧠 Contexte du projet

Ce projet a été réalisé dans le cadre du module **Biométrie Médicale** à l’Université Mouloud Mammeri de Tizi-Ouzou (UMMTO).  
Il consiste à développer un **système de reconnaissance faciale** capable d’identifier des individus à partir de leurs images, en utilisant une **architecture de réseau siamois (Siamese Network)**.

---

## 🎯 Objectif

L’objectif principal est de concevoir un modèle robuste et rapide permettant de comparer deux visages et de déterminer s’ils appartiennent à la même personne, en s’appuyant sur une approche **d’apprentissage profond** et **de calcul de distance d’embedding**.

---

## ⚙️ Technologies utilisées

- 🐍 **Python 3.10+**
- 🔶 **TensorFlow / Keras**
- 📊 **NumPy**, **Matplotlib**
- 🧩 **Olivetti Faces Dataset**
- 🧠 **Réseau Siamese CNN**
- 💾 **HDF5 / Checkpoint** pour la sauvegarde du modèle

---

## 🧩 Architecture du modèle

Le système repose sur une architecture **Siamese**, composée de deux réseaux convolutifs identiques partageant les mêmes poids :

```
Image A → Embedding Network → Vector A
Image B → Embedding Network → Vector B
Distance Layer → Similarity (0–1)
```

### 🧱 Étapes principales :
1. **Préparation du dataset** (Olivetti Faces)
2. **Génération de paires positives et négatives**
3. **Définition du modèle d’embedding CNN**
4. **Création de la DistanceLayer personnalisée**
5. **Construction du modèle Siamese**
6. **Entraînement avec Binary Cross-Entropy**
7. **Évaluation et sauvegarde du modèle**

---

## 📊 Résultats obtenus

| Phase | Précision | Observations |
|-------|------------|---------------|
| Entraînement | **93%** | Très bonne convergence |
| Validation | **88.75%** | Bonne généralisation |

Le modèle démontre une **forte capacité à différencier les visages** même en présence de variations de lumière, de pose ou d’expression.

---

## 🧠 Pourquoi un modèle Siamese ?

Contrairement à un CNN classique, le modèle Siamese ne classe pas les visages par catégories, mais **mesure la similarité entre deux images**.  
Cela permet d’ajouter de nouveaux individus **sans réentraîner entièrement le modèle** — un grand avantage pratique.

---

## 🧪 Exemple de code (extrait simplifié)

```python
# Définition du modèle d'embedding
inputs = keras.Input(shape=(64, 64, 1))
x = layers.Conv2D(64, (3,3), activation="relu")(inputs)
x = layers.MaxPooling2D()(x)
x = layers.Flatten()(x)
outputs = layers.Dense(1024, activation="sigmoid")(x)
embedding = keras.Model(inputs, outputs, name="Embedding")

# Couche Distance
class DistanceLayer(layers.Layer):
    def call(self, anchor, compare):
        return tf.sqrt(tf.reduce_sum(tf.square(anchor - compare), axis=1, keepdims=True))

# Modèle Siamese
anchor_input = keras.Input(shape=(64, 64, 1))
compare_input = keras.Input(shape=(64, 64, 1))
distances = DistanceLayer()(embedding(anchor_input), embedding(compare_input))
outputs = layers.Dense(1, activation="sigmoid")(distances)
siamese_model = keras.Model([anchor_input, compare_input], outputs)
```

---

## 🧠 Difficultés rencontrées

- Variations d’éclairage et de pose  
- Expressions faciales changeantes  
- Ajout de nouvelles personnes sans réentraînement complet  
- Optimisation du modèle pour éviter le surapprentissage

---

## 💾 Sauvegarde et déploiement

Le modèle entraîné est sauvegardé sous format `.h5` pour être réutilisé sans nouvelle phase d’entraînement :
```python
siamese_model.save("face_recognition_siamese.h5")
```

---

## 📘 Auteurs

**Amine Belkessa**  
🎓 Université Mouloud Mammeri de Tizi-Ouzou (UMMTO)  
✉️ amine.belkessa@univ-rouen.fr  
📚 Projet de biométrie médicale — 2024

---

## 📜 Licence
Projet académique — utilisation éducative et de recherche uniquement.
