## Read the dataset
import pandas as pd                       ## Pandas = the table/dataframe library
df= pd.read_csv("G:/Metro_Interstate_Traffic_Volume.csv")                 ## Load the dataset from a csv file
print(df.head())             ##peak at thr first 5 rows
print(df.info())              ## see column names, data taypes and missing counts


df["date_time"] = pd.to_datetime(df["date_time"])   # parse the timestamp string
df["hour"] = df["date_time"].dt.hour                # 0-23  <- the key predictor
df["day_of_week"] = df["date_time"].dt.dayofweek    # 0=Mon ... 6=Sun
df["month"] = df["date_time"].dt.month              # 1-12
df = df.drop(columns=["date_time"])                 # drop the raw string
df = df.drop(columns=["holiday"])

## Split into features(X) and target(Y)
Target="traffic_volume"   ## name of the column you must predict
x=df.drop(columns=[Target])     ## X= all input columns but not Target
y=df[Target]             ## Y= the answer the model learns to predict
####################################################################################33
## Imports for preprocessing
from sklearn.compose import ColumnTransformer
# Applies different steps to different columns
from sklearn.pipeline import Pipeline
# Chains steps together, run in order
from sklearn.impute import SimpleImputer
# Fills in missing values (NAN)
from sklearn.preprocessing import StandardScaler
# Rescale numbers to a common range
from sklearn.preprocessing import OneHotEncoder
# Encodes nominal(unordered) categories
from sklearn.preprocessing import OrdinalEncoder
# Encodes ordinal(ordered) categories

## Sort the columns into 3 types (a categorical column is either nominal or ordinal)

# 4a) ordinal: ordered categories (e.g.  low<medium<high). only you can know these, so list them by hand
# and give each column's order.
## Here we dont have ordinal features but we write it as an example:
# Example:
####### ordinal_features=["size"]      <----- edit: your order columns
####### ordinal_categories=[["low","medium","high"]]            <------ edit: order of each (worst--->best)

#4b) numeric: auto_detected/ any numeric dtype column, minus anything already ordinal.
numeric_features = [c for c in x.select_dtypes(include="number").columns]

#4c) nominal: whatever categorical columns are left over (unordered, e.g. city, brand).
nominal_features = [c for c in x.columns
                    if c not in numeric_features]

# Sanity check: did each column land right? 
print("numeric:", numeric_features)
#print("ordinal:",ordinal_features)
print("nominal:", nominal_features)


#Build one pipeline per type/ each one fills missing values first, then transforms

# Numeric: fill gaps with the column's median, then scale to mean 0 and std 1.
numeric_pipe = Pipeline([
    ("impute",SimpleImputer(strategy="median")), #median=robust to outliers.
    ("scale",StandardScaler()),   # Put all numbers on one scale.
])

# Ordinal: fill gaps with the most frequent category, then encode keeping order.
# ordinal_pipe= Pipeline([
#     ("impute",SimpleImputer(strategy="most_frequent")),
#                             mode= a sensible category)
#      ("encode",OrdinalEncoder(categories=ordinal_categories
#                                 #feed in the orders from step 4a
#                                handle_unknown="use_encoded_value",
#                                  #a category unseen in training...
#                                 unknown_value=-1,
#                                  #.. becomes -1 instead of crashing)),
#)]


#Nominal: fill gaps with the most frequent category, then one_hot_encode.

nominal_pipe= Pipeline([
    ("impute",SimpleImputer(strategy="most_frequent")),
    # mode= a sensible category
    ("encode",OneHotEncoder(
        handle_unknown="ignore",
    # unseen category --> all zeros row
        sparse_output=False,
    # return a normal(dense) array)
    )),
])


## Combine each pipeline runs only on its own columns.

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, numeric_features),
        # ("ord", ordinal_pipe, ordinal_features),
        ("nom", nominal_pipe, nominal_features),
    ]
)



# we now implement the things we converted
X_transformed = preprocessor.fit_transform(df)

# convert to data frame
df_transformed = pd.DataFrame(X_transformed)

# see first rows
print(df_transformed.head())



## Regression model
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor 
from sklearn.metrics import r2_score, mean_absolute_error

SEED = 42                                                # fixed seed -> reproducible results

# bundle preprocessing + model into ONE object
model = Pipeline([
    ("prep", preprocessor),                              # your preprocessing from above
    ("reg", KNeighborsRegressor(n_neighbors=5)),           # use all CPU cores (faster)
])

# split off part of the data to test on
x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=SEED)

model.fit(x_train, y_train)                              # learn from the training part
pred = model.predict(x_val)                              # predict on the held-out part

print("R2 :", round(r2_score(y_val, pred), 4))           # 1.0 = perfect; higher = better
print("MAE:", round(mean_absolute_error(y_val, pred), 1))# average error, in traffic-count units




