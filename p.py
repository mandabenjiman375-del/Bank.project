import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
data=pd.read_csv(r"C:\Users\Lenovo\Downloads\archive (10)\bank.csv")
print(data.head())
print(data.shape)
print(data.info())
print(data.isnull().sum())

print(data.drop('pdays',axis=1))

print(plt.figure(figsize=(10,10)))
print(sns.boxplot(data))
print(plt.show())
        
print(data['balance'].skew())   

pt=PowerTransformer(method='yeo-johnson')
data['balance']=pt.fit_transform(data[['balance']])

print(data['balance'].skew())  

data['duration']=np.log1p(data['duration'])
#data['pdays']=np.log1p(data['pdays'])

print(plt.figure(figsize=(10,10)))
print(sns.boxplot(data))
print(plt.show())

#data encoding
binary=['default','housing','loan','deposit']
for col in binary:
    data[col]=data[col].map({'yes':1,'no':0})

data=pd.get_dummies(data,columns=['job','marital','education','contact','month','poutcome',],drop_first=True)

bool_val=data.select_dtypes(include='bool').columns
data[bool_val]=data[bool_val].astype(int)

print(data.head())

print(data.info())

#split the features
data = data[['age','balance','duration','campaign','previous','deposit']]
x=data.drop('deposit',axis=1)
y=data['deposit']

#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

pipeline=Pipeline([

    ('scaler',StandardScaler()),
    ('model',LogisticRegression(max_iter=1000))
])

print(pipeline.fit(x_train,y_train))

y_pred = pipeline.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

with open('model.pkl','wb')as f:
    pickle.dump(pipeline,f)






