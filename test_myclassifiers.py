import numpy as np

from mysklearn.myclassifiers import MyNaiveBayesClassifier

from scipy import stats
import mysklearn.myutils as utils

from mysklearn.myclassifiers import MyKNeighborsClassifier,\
    MyDummyClassifier

# note: order is actual/received student value, expected/solution
def test_kneighbors_classifier_kneighbors():
    # checks if the correct distances and kNN indices are calculated using kNN classification

    # example #1  (4 instances)
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    X_test = [[0.5, 0]]
    mykNN = MyKNeighborsClassifier()
    mykNN.fit(X_train_class_example1, y_train_class_example1)
    distances, neighbor_indices = mykNN.kneighbors(X_test)

    assert np.allclose(distances, [[0.17, 0.5, 0.5]]) # checks if the distances between the kNN and tested x-values is corrected
    assert neighbor_indices == [[2,1,3]] # checks if the closest kNN indices are the same as predicted

    # example #2 (8 instances)
    # assume normalized
    X_train_class_example2 = [
            [3, 2],
            [6, 6],
            [4, 1],
            [4, 4],
            [1, 2],
            [2, 0],
            [0, 3],
            [1, 6]]

    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]

    X_test = [[2, 3]]
    mykNN.fit(X_train_class_example2, y_train_class_example2)
    distances, neighbor_indices = mykNN.kneighbors(X_test)

    assert np.allclose(distances, [[1.414, 1.414, 2.0]], atol= 0.01) # atol needed to be set due to rounding differences between desk calculation and predicted
    assert neighbor_indices == [[0, 4, 6]]

    # from Bramer
    header_bramer_example = ["Attribute 1", "Attribute 2"]
    X_train_bramer_example = [
        [0.8, 6.3],
        [1.4, 8.1],
        [2.1, 7.4],
        [2.6, 14.3],
        [6.8, 12.6],
        [8.8, 9.8],
        [9.2, 11.6],
        [10.8, 9.6],
        [11.8, 9.9],
        [12.4, 6.5],
        [12.8, 1.1],
        [14.0, 19.9],
        [14.2, 18.5],
        [15.6, 17.4],
        [15.8, 12.2],
        [16.6, 6.7],
        [17.4, 4.5],
        [18.2, 6.9],
        [19.0, 3.4],
        [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
            "-", "-", "+", "+", "+", "-", "+"]
    
    X_test = [[9.1, 11]]
    mykNN = MyKNeighborsClassifier(n_neighbors=5) # in the exercise solution in Bramer, 5 nearest neighbors are found
    mykNN.fit(X_train_bramer_example, y_train_bramer_example)
    distances, neighbor_indices = mykNN.kneighbors(X_test)
    assert np.allclose(distances, [[0.608, 1.237, 2.202, 2.802, 2.915]], atol= 0.01)
    assert neighbor_indices == [[6, 5, 7, 4, 8]]


def test_kneighbors_classifier_predict():
    # checks to see if the correct classifier to set using the kNN classification

    # example #1  (4 instances)
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    X_test = [[0.5, 0]]
    mykNN = MyKNeighborsClassifier()
    mykNN.fit(X_train_class_example1, y_train_class_example1)
    assert mykNN.predict(X_test) == ["good"] # checks if the correct classification is set (most frequent y-value out of the kNN)

    # example #2 (8 instances)
    # assume normalized
    X_train_class_example2 = [
            [3, 2],
            [6, 6],
            [4, 1],
            [4, 4],
            [1, 2],
            [2, 0],
            [0, 3],
            [1, 6]]

    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]
    X_test = [[2, 3]]
    mykNN.fit(X_train_class_example2, y_train_class_example2)
    assert mykNN.predict(X_test) == ["yes"]

    # from Bramer
    header_bramer_example = ["Attribute 1", "Attribute 2"]
    X_train_bramer_example = [
        [0.8, 6.3],
        [1.4, 8.1],
        [2.1, 7.4],
        [2.6, 14.3],
        [6.8, 12.6],
        [8.8, 9.8],
        [9.2, 11.6],
        [10.8, 9.6],
        [11.8, 9.9],
        [12.4, 6.5],
        [12.8, 1.1],
        [14.0, 19.9],
        [14.2, 18.5],
        [15.6, 17.4],
        [15.8, 12.2],
        [16.6, 6.7],
        [17.4, 4.5],
        [18.2, 6.9],
        [19.0, 3.4],
        [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
            "-", "-", "+", "+", "+", "-", "+"]
    
    X_test = [[9.1, 11]]
    mykNN = MyKNeighborsClassifier(n_neighbors=5)
    mykNN.fit(X_train_bramer_example, y_train_bramer_example)
    assert mykNN.predict(X_test) == ["+"]
    

def test_dummy_classifier_fit():
    # checks to see if the most frequent y-value is found

    X_train = [[val] for val in range(0, 100)] 
    myDummy = MyDummyClassifier()

    y_train = list(np.random.choice(["yes", "no"], 100, replace=True, p=[0.7, 0.3]))
    myDummy.fit(X_train, y_train)
    assert myDummy.most_common_label == "yes" # since 70% of y-values is "yes"
    
    y_train = list(np.random.choice(["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))
    myDummy.fit(X_train, y_train)
    assert myDummy.most_common_label == "no" # since 60% of y-values is "no"

    y_train = list(np.random.choice([1, 2, 3], 100, replace = True, p = [0.2, 0.1, 0.7]))
    myDummy.fit(X_train, y_train)
    assert myDummy.most_common_label == 3 # since 70% of y-values is 3


def test_dummy_classifier_predict():
    # checks to see if classifier for X-tests are set to most frequent y-value in y-train

    X_train = [[val] for val in range(0, 100)] # X_train doesn't technically matter when predicting y-value
    myDummy = MyDummyClassifier()

    y_train = list(np.random.choice(["yes", "no"], 100, replace=True, p=[0.7, 0.3]))
    myDummy.fit(X_train, y_train)
    X_test = [[150], [200]]
    assert myDummy.predict(X_test) == ["yes", "yes"] # since most frequent y-value is "yes", predicted y is set to "yes"
    
    y_train = list(np.random.choice(["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))
    myDummy.fit(X_train, y_train)
    X_test = [[-30]]
    assert myDummy.predict(X_test) == ["no"] # since most frequent y-value is "no", predicted y is set to "no"
    

    y_train = list(np.random.choice([1, 2, 3], 100, replace = True, p = [0.2, 0.1, 0.7]))
    myDummy.fit(X_train, y_train)
    X_test = [[0], [200]]
    assert myDummy.predict(X_test) == [3, 3] # since most frequent y-value is 3, predicted y is set to 3 

def test_naive_bayes_classifier_fit():
    myNaive = MyNaiveBayesClassifier() # reused for all examples

    # in-class Naive Bayes example (lab task #1)
    header_inclass_example = ["att1", "att2"]
    X_train_inclass_example = [
        [1, 5], # yes
        [2, 6], # yes
        [1, 5], # no
        [1, 5], # no
        [1, 6], # yes
        [2, 6], # no
        [1, 5], # yes
        [1, 6] # yes
    ]
    y_train_inclass_example = ["yes", "yes", "no", "no", "yes", "no", "yes", "yes"]

    myNaive.fit(X_train_inclass_example, y_train_inclass_example)

    assert myNaive.priors == {'yes': 5/8, 'no': 3/8} # 5 "yes"'s and 3 "no"'s out of 8 rows
    
    expected_conditionals = {'yes': [{1: 4/5, 2: 1/5}, {5: 2/5, 6: 3/5}], 'no': [{1: 2/3, 2: 1/3}, {5: 2/3, 6: 1/3}]}
    for key in myNaive.conditionals: # for 'yes': [{1: 4/5, 2: 1/5}, {5: 2/5, 6: 3/5}]
        for index, column in enumerate(myNaive.conditionals[key]): # for 0, {1: 4/5, 2: 1/5}
            for pred_key, value in column.items(): # for 1, 4/5
                assert value ==  expected_conditionals[key][index][pred_key] # 4/5

    # LA7 (fake) iPhone purchases dataset
    header_iphone = ["standing", "job_status", "credit_rating"]
    X_train_iphone = [
        [1, 3, "fair"],
        [1, 3, "excellent"],
        [2, 3, "fair"],
        [2, 2, "fair"],
        [2, 1, "fair"],
        [2, 1, "excellent"],
        [2, 1, "excellent"],
        [1, 2, "fair"],
        [1, 1, "fair"],
        [2, 2, "fair"],
        [1, 2, "excellent"],
        [2, 2, "excellent"],
        [2, 3, "fair"],
        [2, 2, "excellent"],
        [2, 3, "fair"]
    ]
    y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no", "yes"]
    myNaive.fit(X_train_iphone, y_train_iphone)

    expected_priors = {'no': 5/15, 'yes': 10/15}

    for key in myNaive.priors:
        assert myNaive.priors[key] == expected_priors[key]

    expected_conditionals = {'yes': [{1: 2/10, 2: 8/10}, {1: 3/10, 2: 4/10, 3: 3/10}, {'fair': 7/10, 'excellent': 3/10}], 
                             'no': [{1: 3/5, 2: 2/5}, {1: 1/5, 2: 2/5, 3: 2/5}, {'fair': 2/5, 'excellent': 3/5}]}
    
    for key in myNaive.conditionals:
        for index, column in enumerate(myNaive.conditionals[key]):
            for pred_key, value in column.items():
                assert value ==  expected_conditionals[key][index][pred_key]

    # Bramer 3.2 train dataset
    header_train = ["day", "season", "wind", "rain"]
    X_train_train = [
        ["weekday", "spring", "none", "none"], # on time
        ["weekday", "winter", "none", "slight"], # on time
        ["weekday", "winter", "none", "slight"], # on time
        ["weekday", "winter", "high", "heavy"], # late
        ["saturday", "summer", "normal", "none"], # on time
        ["weekday", "autumn", "normal", "none"], # very late
        ["holiday", "summer", "high", "slight"], # on time
        ["sunday", "summer", "normal", "none"], # on time
        ["weekday", "winter", "high", "heavy"], # very late
        ["weekday", "summer", "none", "slight"], # on time
        ["saturday", "spring", "high", "heavy"], # cancelled
        ["weekday", "summer", "high", "slight"], # on time
        ["saturday", "winter", "normal", "none"], # late
        ["weekday", "summer", "high", "none"], # on time
        ["weekday", "winter", "normal", "heavy"], # very late
        ["saturday", "autumn", "high", "slight"], # on time
        ["weekday", "autumn", "none", "heavy"], # on time
        ["holiday", "spring", "normal", "slight"], # on time
        ["weekday", "spring", "normal", "none"], # on time
        ["weekday", "spring", "normal", "slight"] # on time
    ]
    y_train_train = ["on time", "on time", "on time", "late", "on time", "very late", "on time",
                    "on time", "very late", "on time", "cancelled", "on time", "late", "on time",
                    "very late", "on time", "on time", "on time", "on time", "on time"]
    
    myNaive.fit(X_train_train, y_train_train)

    expected_priors = {'on time': 14/20, 'late': 2/20, 'very late': 3/20, 'cancelled': 1/20}
    for key in myNaive.priors:
        assert myNaive.priors[key] == expected_priors[key]

    expected_conditionals = {'on time': [{'weekday': 9/14, 'saturday': 2/14, 'holiday': 2/14, 'sunday': 1/14},
                                       {'spring': 4/14, 'winter': 2/14, 'autumn': 2/14, 'summer': 6/14}, 
                                       {'none': 5/14, 'high': 4/14, 'normal': 5/14},
                                       {'none': 5/14, 'slight': 8/14, 'heavy': 1/14}],
                            'late': [{'weekday': 1/2, 'saturday': 1/2, 'holiday': 0/2, 'sunday': 0/2},
                                       {'spring': 0/2, 'winter': 2/2, 'autumn': 0/2, 'summer': 0/2}, 
                                       {'none': 0/2, 'high': 1/2, 'normal': 1/2},
                                       {'none': 1/2, 'slight': 0/2, 'heavy': 1/2}],
                            'very late': [{'weekday': 3/3, 'saturday': 0/3, 'holiday': 0/3, 'sunday': 0/3},
                                       {'spring': 0/3, 'winter': 2/3, 'autumn': 1/3, 'summer': 0/3}, 
                                       {'none': 0/3, 'high': 1/3, 'normal': 2/3},
                                       {'none': 1/3, 'slight': 0/3, 'heavy': 2/3}],
                            'cancelled': [{'weekday': 0/1, 'saturday': 1/1, 'holiday': 0/1, 'sunday': 0/1},
                                       {'spring': 1/1, 'winter': 0/1, 'autumn': 0/1, 'summer': 0/1}, 
                                       {'none': 0/1, 'high': 1/1, 'normal': 0/1},
                                       {'none': 0/1, 'slight': 0/1, 'heavy': 1/1}]}

    for key in myNaive.conditionals:
        for index, column in enumerate(myNaive.conditionals[key]):
            for pred_key, value in column.items():
                assert value ==  expected_conditionals[key][index][pred_key]
    
    
def test_naive_bayes_classifier_predict():
    # in-class Naive Bayes example (lab task #1)
    header_inclass_example = ["att1", "att2"]
    X_train_inclass_example = [
        [1, 5], # yes
        [2, 6], # yes
        [1, 5], # no
        [1, 5], # no
        [1, 6], # yes
        [2, 6], # no
        [1, 5], # yes
        [1, 6] # yes
    ]
    y_train_inclass_example = ["yes", "yes", "no", "no", "yes", "no", "yes", "yes"]

    myNaive = MyNaiveBayesClassifier()
    myNaive.fit(X_train_inclass_example, y_train_inclass_example)
    X_test = [[1, 5]]

    # yes: P(yes) * P(1 | yes) * P(5 | yes) ==> (5/8)(4/5)(2/5) = 0.2
    # no: P(no) * (1 | no) * P(5 | no) ==> (3/8)(2/3)(2/3) = 0.17
    # since yes > no --> class = yes
    assert myNaive.predict(X_test) == ["yes"] 

    header_iphone = ["standing", "job_status", "credit_rating"]
    X_train_iphone = [
        [1, 3, "fair"],
        [1, 3, "excellent"],
        [2, 3, "fair"],
        [2, 2, "fair"],
        [2, 1, "fair"],
        [2, 1, "excellent"],
        [2, 1, "excellent"],
        [1, 2, "fair"],
        [1, 1, "fair"],
        [2, 2, "fair"],
        [1, 2, "excellent"],
        [2, 2, "excellent"],
        [2, 3, "fair"],
        [2, 2, "excellent"],
        [2, 3, "fair"]
    ]
    y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no", "yes"]
    myNaive.fit(X_train_iphone, y_train_iphone)
    
    X_test = [[2, 2, "fair"], [1, 1, "excellent"]]
    
    # For [2, 2, "fair"]:
    #       yes: (10/15)(8/10)(4/10)(7/10) = 0.149 <--
    #       no: (5/15)(2/5)(2/5)(2/5) = 0.021
    # For [1, 1, "excellent"]:
    #       yes: (10/15)(2/10)(3/10)(3/10) = 0.012 
    #       no: (5/15)(3/5)(1/5)(3/5) = 0.024 <--
    assert myNaive.predict(X_test) == ["yes", "no"]

    header_train = ["day", "season", "wind", "rain"]
    X_train_train = [
        ["weekday", "spring", "none", "none"], # on time
        ["weekday", "winter", "none", "slight"], # on time
        ["weekday", "winter", "none", "slight"], # on time
        ["weekday", "winter", "high", "heavy"], # late
        ["saturday", "summer", "normal", "none"], # on time
        ["weekday", "autumn", "normal", "none"], # very late
        ["holiday", "summer", "high", "slight"], # on time
        ["sunday", "summer", "normal", "none"], # on time
        ["weekday", "winter", "high", "heavy"], # very late
        ["weekday", "summer", "none", "slight"], # on time
        ["saturday", "spring", "high", "heavy"], # cancelled
        ["weekday", "summer", "high", "slight"], # on time
        ["saturday", "winter", "normal", "none"], # late
        ["weekday", "summer", "high", "none"], # on time
        ["weekday", "winter", "normal", "heavy"], # very late
        ["saturday", "autumn", "high", "slight"], # on time
        ["weekday", "autumn", "none", "heavy"], # on time
        ["holiday", "spring", "normal", "slight"], # on time
        ["weekday", "spring", "normal", "none"], # on time
        ["weekday", "spring", "normal", "slight"] # on time
    ]
    y_train_train = ["on time", "on time", "on time", "late", "on time", "very late", "on time",
                    "on time", "very late", "on time", "cancelled", "on time", "late", "on time",
                    "very late", "on time", "on time", "on time", "on time", "on time"]
    
    myNaive.fit(X_train_train, y_train_train)
    X_test = [["weekday", "winter", "high", "heavy"], 
              ["weekday", "summer", "high", "heavy"],
              ["sunday", "summer", "normal", "slight"]]
    assert myNaive.predict(X_test) == ["very late", "on time", "on time"]
