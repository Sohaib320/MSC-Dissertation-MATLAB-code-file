%% main_test.m - Fire Detection Single Image Test

% Load trained network
load('FireDetectionNet.mat','net');

% Load image
[filename, pathname] = uigetfile({'*.jpg;*.png'}, 'Select an Image');
img = imread(fullfile(pathname, filename));

% Preprocess
imgResized = imresize(img,[128 128]);

% Classify
[label, scores] = classify(net, imgResized);

% Confidence
confidence = max(scores)*100;

% Display
imshow(img);
title(sprintf("Prediction: %s (%.2f%%)", string(label), confidence));
