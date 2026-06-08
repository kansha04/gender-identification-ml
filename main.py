from sklearn import tree
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# [height, weight, shoe size]
X = [[175, 68, 42], [182, 75, 43], [168, 62, 39], [190, 85, 45], [178, 72, 41], [165, 58, 38], [188, 82, 44],
     [172, 65, 40], [185, 78, 43], [170, 63, 39], [195, 90, 45],
     [160, 52, 37], [158, 50, 36], [163, 54, 38], [171, 60, 39], [174, 64, 40],
     [180, 80, 42], [192, 88, 44], [186, 76, 43], [177, 70, 41], [183, 77, 43]]

Y = ["male", "male", "female", "male", "male", "female", "male", "female", "male", "female", "male",
     "female", "female", "female", "female", "female",
     "male", "male", "male", "male", "male"]
#    0       1        2       3       4         5      6       7        8       9         10#                                                    ^ changed this from "male" to "female"

# 1. Decision Tree
clf_tree = tree.DecisionTreeClassifier()
clf_tree.fit(X, Y)

# 2. K-Nearest Neighbors
clf_knn = KNeighborsClassifier(n_neighbors=3)
clf_knn.fit(X, Y)

# 3. Logistic Regression
clf_lr = LogisticRegression()
clf_lr.fit(X, Y)

test_person = [[159, 60, 38]]

print("Decision Tree:", clf_tree.predict(test_person))
print("KNN:", clf_knn.predict(test_person))
print("Logistic Regression:", clf_lr.predict(test_person))