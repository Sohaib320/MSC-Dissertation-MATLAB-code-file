%% main_train.m - Fire Detection Training Script

% Clear workspace and set random seed
clear; clc; close all;
rng(1);   % reproducibility

%% Step 1: Load Dataset
datasetPath = 'C:\Users\sohai\Desktop\fire_dataset\fire_dataset'; % <-- your dataset path
imds = imageDatastore(datasetPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Display dataset count
tbl = countEachLabel(imds);
disp('Dataset distribution:');
disp(tbl);

%% Step 2: Split into Training and Testing
[imdsTrain, imdsTest] = splitEachLabel(imds, 0.7, 'randomized');

disp('Training set:');
disp(countEachLabel(imdsTrain));

disp('Testing set:');
disp(countEachLabel(imdsTest));

%% Step 3: Data Augmentation
imageAugmenter = imageDataAugmenter( ...
    'RandRotation', [-10, 10], ...
    'RandXTranslation', [-5 5], ...
    'RandYTranslation', [-5 5], ...
    'RandXReflection', true);

augimdsTrain = augmentedImageDatastore([128 128], imdsTrain, ...
    'DataAugmentation', imageAugmenter, ...
    'ColorPreprocessing','gray2rgb');

augimdsTest = augmentedImageDatastore([128 128], imdsTest, ...
    'ColorPreprocessing','gray2rgb');

%% Step 4: Define CNN Architecture
layers = [
    imageInputLayer([128 128 3])

    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer

    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,64,'Padding','same')
    batchNormalizationLayer
    reluLayer

    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,128,'Padding','same')
    batchNormalizationLayer
    reluLayer

    fullyConnectedLayer(256)
    reluLayer
    dropoutLayer(0.5)

    fullyConnectedLayer(numel(categories(imds.Labels)))
    softmaxLayer
    classificationLayer];

%% Step 5: Training Options
options = trainingOptions('adam', ...
    'MaxEpochs', 20, ...
    'MiniBatchSize', 32, ...
    'ValidationData', augimdsTest, ...
    'ValidationFrequency', 10, ...
    'Plots','training-progress', ...
    'Verbose', true);

%% Step 6: Train the CNN
net = trainNetwork(augimdsTrain, layers, options);

%% Step 7: Evaluate Model
% Predictions on test set
[YPred, scores] = classify(net, augimdsTest);
YTrue = imdsTest.Labels;

% Accuracy
accuracy = mean(YPred == YTrue) * 100;
fprintf('Test Accuracy: %.2f%%\n', accuracy);

% Confusion Matrix
figure;
plotconfusion(YTrue, YPred);
title('Confusion Matrix');

% Precision, Recall, F1
C = confusionmat(YTrue, YPred);
precision = diag(C)./sum(C,1)';
recall = diag(C)./sum(C,2);
f1 = 2*(precision.*recall)./(precision+recall);

T = table(categories(YTrue), precision, recall, f1, ...
    'VariableNames', {'Class','Precision','Recall','F1_Score'});
disp(T);

%% Step 8: Save the trained model
save('FireDetectionNet.mat','net');
disp('Trained model saved as FireDetectionNet.mat');

