from mysklearn import myutils as utils

class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): number of k neighbors
        X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples

    Notes:
        Loosely based on sklearn's KNeighborsClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
        Assumes data has been properly normalized before use.
    """
    def __init__(self, n_neighbors=3):
        """Initializer for MyKNeighborsClassifier.

        Args:
            n_neighbors(int): number of k neighbors
        """
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Fits a kNN classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since kNN is a lazy learning algorithm, this method just stores X_train and y_train
        """
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        """Determines the k closes neighbors of each test instance.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            distances(list of list of float): 2D list of k nearest neighbor distances
                for each instance in X_test
            neighbor_indices(list of list of int): 2D list of k nearest neighbor
                indices in X_train (parallel to distances)
        """

        all_distances = []
        nearest_neighbors = []

        for test_instance in X_test:
            dists = []
            for x_index, train_instance in enumerate(self.X_train):
                d = utils.distance(train_instance, test_instance)
                dists.append((d, x_index))
            dists.sort()
            k_nn = dists[:self.n_neighbors]
            
            all_distances.append([distance for distance, index in k_nn])
            nearest_neighbors.append([index for distance, index in k_nn])

        return all_distances, nearest_neighbors

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """

        distances, neighbors = self.kneighbors(X_test)

        y_pred = []

        for x_test_index in neighbors:
            
            curr_y_pred = {}
            for x_index in x_test_index:
                if self.y_train[x_index] not in curr_y_pred:
                    curr_y_pred[self.y_train[x_index]] = 1
                else:
                    curr_y_pred[self.y_train[x_index]] += 1
            
            sorted_y_pred = sorted(curr_y_pred.items(),key = lambda x:x[1], reverse=True)
            y_pred.append(sorted_y_pred)
        
        all_predicted_y = []

        for curr_y_value in y_pred:
            all_predicted_y.append(curr_y_value[0][0])
    
    
        return all_predicted_y

class MyDummyClassifier:
    """Represents a "dummy" classifier using the "most_frequent" strategy.
        The most_frequent strategy is a Zero-R classifier, meaning it ignores
        X_train and produces zero "rules" from it. Instead, it only uses
        y_train to see what the most frequent class label is. That is
        always the dummy classifier's prediction, regardless of X_test.

    Attributes:
        most_common_label(obj): whatever the most frequent class label in the
            y_train passed into fit()

    Notes:
        Loosely based on sklearn's DummyClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
    """
    def __init__(self):
        """Initializer for DummyClassifier.

        """
        self.most_common_label = None

    def fit(self, X_train, y_train):
        """Fits a dummy classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Zero-R only predicts the most frequent class label, this method
                only saves the most frequent class label.
        """

        frequency = utils.get_frequency(y_train)
        sorted_frequency = sorted(frequency.items(), key = lambda x:x[1], reverse = True)
        
        self.most_common_label = sorted_frequency[0][0]

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """

        y_pred = []
        for __ in X_test:
            y_pred.append(self.most_common_label)

        return y_pred


class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(dictionary of float values): The prior probabilities computed for each label in the training set.
            priors: {label1: P(label1), label2: P(label2), etc.}

        conditionals(dictionary of lists of dictionary of float values): The conditional probabilities 
            computed for each attribute value/label pair in the training set.
            conditionals: {label1: [{attribute1: P(attribute1|label1), attribute2: P(attribute2|label1)}],
                           label2: [{attribute1: P(attribute1|label2), attribute2: P(attribute2|label2)}]}

    Notes:
        Loosely based on sklearn's Naive Bayes classifiers: https://scikit-learn.org/stable/modules/naive_bayes.html
        You may add additional instance attributes if you would like, just be sure to update this docstring
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyNaiveBayesClassifier.
        """
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Fits a Naive Bayes classifier to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples)
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Naive Bayes is an eager learning algorithm, this method computes the prior probabilities
                and the conditional probabilities for the training data.
            You are free to choose the most appropriate data structures for storing the priors
                and conditionals.
        """
        
        self.priors = {}

        classes = utils.get_frequency(y_train) # finds unique class labels in y_train

        for y_class in classes.keys():
            # sets class label key to (frequency in y_train)/(total rows in y_train) = P(class_label)
            self.priors[y_class] = (classes[y_class] / len(y_train)) 
        
        # following loop creates a 2d list of each column (instead of each row)
        columns = []
        for col_index in range(len(X_train[0])):
            column = [X_train[row_index][col_index] for row_index in range(len(X_train))] 
            columns.append(column)
        
        class_vals = {}
        for key in classes.keys(): # for each unique class
            classifier = []
            for row in columns:
                col_val_freq = {}
                for index, value in enumerate(row): # traverses down each column values
                    if y_train[index] == key:
                        if value in col_val_freq.keys(): # finds numerator for each conditional
                            col_val_freq[value] += 1
                        else:
                            col_val_freq[value] = 1
                
                col_vals = {}

                myKeys = list(col_val_freq.keys())
                myKeys.sort() # sorts keys so all class label's conditional is in the same order
                # order for classes is ascending if numerical, alphabetical if string

                col_val_freq = {i: col_val_freq[i] for i in myKeys} # reorders conditionals to ascending/alphabetical

                for col in col_val_freq.keys():
                    col_vals[col] = col_val_freq[col] / classes[key] # sets conditional to fraction of number of attributes in class label
                
                classifier.append(col_vals) # so conditional is divided using a list by class label

            class_vals[key] = classifier # so each conditional set (by label) is divided using a dictionary
            self.conditionals = class_vals

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_pred = []
        for row in X_test:
            calc_compare = {}
            for key in self.conditionals:
                calculation = 1 # set to 1 since we're multiplying - can't be 0 or else it will equal 0
                for index, value in enumerate(row):
                    try:
                        calculation *= self.conditionals[key][index][value] # multiplies each conditional based on class label, attribute, and attribute value
                    except KeyError: # in case value is 0 (not sure why it doesn't work without this, since 0 * number = 0)
                        calculation = 0
                
                calc_compare[key] = calculation * self.priors[key] # multiplies by class label probability
            highest_num = 0
            
            # finds highest calculation for each set of labels for each test value
            for key in calc_compare:
                if calc_compare[key] > highest_num:
                    highest_num = calc_compare[key]
                    highest_num_key = key
            y_pred.append(highest_num_key) # highest value's class label is added into a y_pred

        return y_pred
