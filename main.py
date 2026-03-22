import pandas as pd 
import numpy as np
import os
import joblib
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score


def build_pipeline():
    age_pipeline = Pipeline(steps=[
        ('impute_median', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])
    embarked_pipeline =  Pipeline(steps=[
        ('impute_most_frq', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(drop='first', sparse_output=False))
    ])
    family_pipeline = Pipeline(steps=[
        ('FamilySize', StandardScaler())
    ])
    sex_pipeline = Pipeline(steps=[
            ('oe', OrdinalEncoder(categories=[['male', 'female']], dtype='int32')) 
    ])
    fare_pipeline = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='mean')),
        ('robust', RobustScaler())
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('age', age_pipeline,['Age']),
            ('emabarked', embarked_pipeline,['Embarked']),
            ('family', family_pipeline,['Family']),
            ('sex',sex_pipeline, ['Sex']),
            ('fare',fare_pipeline, ['Fare'] )
            
        ],remainder="passthrough"
    ) 
    final_pipeline = Pipeline(steps = [
        ('preprocessor', preprocessor)
    ])
    return final_pipeline

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

if not os.path.exists(MODEL_FILE):
    X = pd.read_csv('train.csv', usecols=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked'])
    y = pd.read_csv('train.csv', usecols=['Survived'])['Survived']
    
    X['Family'] = X['SibSp'] + X['Parch']
    X = X.drop(['SibSp', 'Parch'], axis = 1)
    
    final_pipeline = build_pipeline()
    
    X_transformed = final_pipeline.fit_transform(X)
    
    model = GradientBoostingClassifier(random_state= 42)
    model.fit(X_transformed,y)
    
    joblib.dump(model, MODEL_FILE)
    joblib.dump(final_pipeline, PIPELINE_FILE)
    
else: 
    X_test = pd.read_csv('test.csv', usecols=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked'])
    passengers_id = pd.read_csv('test.csv', usecols =['PassengerId'])['PassengerId']
    
    X_test['Family'] = X_test['SibSp'] + X_test['Parch']
    X_test = X_test.drop(['SibSp', 'Parch'], axis = 1)
    
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    X_test_transformed = pipeline.transform(X_test)
    
    predictions = model.predict(X_test_transformed)
    
    if os.path.exists('gender_submission.csv'):
        y_true = pd.read_csv('gender_submission.csv')['Survived']
        test_accuracy = accuracy_score(y_true, predictions)
        print(f"Test accuracy score (vs gender_submission.csv): {test_accuracy:.4f}")

    output_data = pd.DataFrame({
        "PassengerId": passengers_id,
        "Survived": predictions
    })
    output_data.to_csv("submission1.csv", index=False)
    print("Inference complete. Results saved to submission.csv")