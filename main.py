import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print("Train ölçüsü:", train_df.shape)
print("Test ölçüsü:", test_df.shape)
print(train_df.head())

print(train_df.info())
print("\nBoş xanaların sayı:")
print(train_df.isnull().sum())

print("Cinsiyyətə görə sağ qalma faizi:")
print(train_df.groupby('Sex')['Survived'].mean())

print("\nBilet sinfinə (Pclass) görə sağ qalma faizi:")
print(train_df.groupby('Pclass')['Survived'].mean())

for df in [train_df, test_df]:
    # Yaşdakı boşluqları median yaş ilə doldururuq
    df['Age'] = df['Age'].fillna(train_df['Age'].median())
    
    # Minmə limanındakı (Embarked) boşluqları ən çox təkrarlanan ('S') dəyərlə doldururuq
    df['Embarked'] = df['Embarked'].fillna(train_df['Embarked'].mode()[0])
    
    # Test datasında 1 ədəd boş olan bilet qiymətini (Fare) median ilə doldururuq
    df['Fare'] = df['Fare'].fillna(train_df['Fare'].median())

for df in [train_df, test_df]:
    # Cinsiyyət sütununu 0 və 1-ə çeviririk
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Embarked sütunu üçün One-Hot Encoding tətbiq edirik
train_df = pd.get_dummies(train_df, columns=['Embarked'], drop_first=True)
test_df = pd.get_dummies(test_df, columns=['Embarked'], drop_first=True)

drop_cols = ['Name', 'Ticket', 'Cabin']
train_df = train_df.drop(columns=drop_cols)
test_df = test_df.drop(columns=drop_cols)

for df in [train_df, test_df]:
    # Sərnişinin özünü (+1) daxil etməklə ümumi ailə üzvlərinin sayını tapırıq
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Sərnişinin tək səyahət edib-etmədiyini göstərən binar sütun yaradırıq
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

for df, raw_path in [(train_df, 'train.csv'), (test_df, 'test.csv')]:
    raw_names = pd.read_csv(raw_path)['Name']
    # Vergül və nöqtə arasındakı titulu mətn əməliyyatı ilə çıxarırıq
    df['Title'] = raw_names.str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Nadir rast gəlinən titulları 'Rare' qrupunda birləşdiririk
    df['Title'] = df['Title'].replace(['Lady', 'Countess', 'Capt', 'Col', 'Don', 
                                       'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')

# Titulları rəqəmlərə çeviririk
title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Rare": 5}
for df in [train_df, test_df]:
    df['Title'] = df['Title'].map(title_mapping).fillna(0)

for df in [train_df, test_df]:
    # Yaşı 5 kateqoriyaya bölürük (uşaq, gənc, orta yaş və s.)
    df['AgeBand'] = pd.cut(df['Age'], bins=[0, 12, 20, 40, 60, 100], labels=[0, 1, 2, 3, 4]).astype(int)

# Öyrənmə üçün istifadə olunmayacaq sütunları çıxarırıq
X = train_df.drop(columns=['PassengerId', 'Survived'])
y = train_df['Survived']

# Test datası üçün də eyni sütun ardıcıllığını saxlayırıq
X_test = test_df.drop(columns=['PassengerId'])

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Yoxlama datası üzərində proqnoz alırıq
val_predictions = model.predict(X_val)
print("Validation Accuracy:", accuracy_score(y_val, val_predictions))

# Modeli bütün train datası (891 sətir) üzərində öyrədirik
final_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
final_model.fit(X, y)

# Test datası (418 sətir) üçün proqnozları alırıq
test_predictions = final_model.predict(X_test)

submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': test_predictions
})

# İndeks nömrələrini fayla yazmamaq üçün index=False veririk
submission.to_csv('submission.csv', index=False)

print("Fayl uğurla yaradıldı! İlk 5 sətir:")
print(submission.head())


