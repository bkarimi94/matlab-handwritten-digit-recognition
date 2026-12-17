% Neural Net Construction
% Bryan Karimi
% MATH 497 - Dr. Brubaker

% Keep trainedDigitNetwork_40x3.mat in the same folder as this script.
% Training images are imported once and then stored in that same MAT file.

% 1. TRAIN OR IDENTIFY

% 's' reads text. strtrim removes extra spaces and lower ignores capitalization.
programChoice = lower(strtrim(input( ...
    'Would you like to "train" more or "identify" an image? ','s')));

% strcmp checks whether the user's answer matches either choice.
while ~strcmp(programChoice,'train') && ~strcmp(programChoice,'identify')

    disp('Invalid choice. Please enter "train" or "identify".');

    programChoice = lower(strtrim(input( ...
        'Would you like to "train" more or "identify" an image? ','s')));

end


% 2. LOAD THE MOST RECENT MODEL D PARAMETERS

% mfilename locates this script and fileparts keeps just its folder.
modelFolder = fileparts(mfilename('fullpath'));

% fullfile joins the folder and file name into one complete path.
savedModel = fullfile(modelFolder,'trainedDigitNetwork_40x3.mat');

% isfile checks that our saved network is beside the script.
if ~isfile(savedModel)

    error('Place trainedDigitNetwork_40x3.mat beside this script in %s',modelFolder);

end

% load reads only the learned parameters, so identification skips all training images.
net = load(savedModel,'A','b','C','numHiddenLayers');

% isfield checks for each saved variable. all requires all four to be present.
if ~all(isfield(net,{'A','b','C','numHiddenLayers'}))

    error('The saved network must contain A, b, C and numHiddenLayers.');

end

% Retrieve the weights and biases that the network has already learned.
A = net.A;
b = net.b;
C = net.C;
numHiddenLayers = net.numHiddenLayers;

% Use Model D's training settings even with older four-variable files.
mu = 0.001;
bitmapProbability = 0.50;
splitSeed = 497;


% Make sure the saved numbers are usable before doing any calculations.
checkModel(A,b,C);


% 3. IDENTIFY ONE DIGIT

if strcmp(programChoice,'identify')

    % Convert the selected image into a column of 784 grayscale values.
    v_test = getTestImageVector();

    % Use the saved network to calculate ten scores and choose the largest.
    [w_test,predictedDigit] = identifyDigit( ...
        v_test,A,b,C,numHiddenLayers);

    % fprintf substitutes the predicted whole number for %d.
    fprintf('\nThe neural network predicts that this image is the digit: %d\n', ...
        predictedDigit);

    % Stop here so identifying a digit never trains or saves the network.
    return;

end


% 4. CONTINUE TRAINING MODEL D

% str2double converts the typed answer into a number.
numSGDSteps = str2double(input( ...
    'How many additional stochastic gradient descent steps would you like to perform? ','s'));

% isfinite rejects invalid numbers and mod checks for a fractional part.
while ~isfinite(numSGDSteps) || numSGDSteps < 1 || mod(numSGDSteps,1) ~= 0

    disp('Invalid choice. Please enter a positive whole number.');

    numSGDSteps = str2double(input( ...
        'How many additional stochastic gradient descent steps would you like to perform? ','s'));

end


% who lists the names inside our MAT file without reading the large image arrays.
names = who('-file',savedModel);

% ismember checks whether all four training arrays have already been saved.
if all(ismember({'V','Y','V_bitmap','Y_bitmap'},names))

    load(savedModel,'V','Y','V_bitmap','Y_bitmap');

else

    % uigetdir opens a folder picker. Only the first training run needs these folders.
    mnistFolder = uigetdir(modelFolder,'Select MNIST training (60,000 images)');

    % isequal checks whether the user pressed Cancel.
    if isequal(mnistFolder,0)
        return;
    end

    bitmapFolder = uigetdir(modelFolder,'Select the full Bitmap dataset (15,200 images)');

    if isequal(bitmapFolder,0)
        return;
    end

    fprintf('\nLoading MNIST training images...\n');
    [V,Y] = getInputVectors(false,mnistFolder,splitSeed);

    fprintf('Loading Bitmap training images...\n');
    [V_bitmap,Y_bitmap] = getInputVectors(true,bitmapFolder,splitSeed);

end


for step = 1:numSGDSteps

    % rand gives a random number between 0 and 1.
    % Each step has a 50 percent chance of using either dataset.
    if rand < bitmapProbability

        [A,b,C] = stochasticGradientDescent( ...
            V_bitmap,Y_bitmap,A,b,C,mu,numHiddenLayers);

    else

        [A,b,C] = stochasticGradientDescent( ...
            V,Y,A,b,C,mu,numHiddenLayers);

    end

end


% 5. SAVE UPDATED PARAMETERS

% Check for invalid numbers before replacing the working copy.
checkModel(A,b,C);

% Store the parameters and training examples together. Save completely before replacing the file.
% tempname gives a temporary location in the same folder so the original survives a failed save.
temporaryFile = [tempname(modelFolder) '.mat'];
save(temporaryFile,'A','b','C','numHiddenLayers','mu','bitmapProbability', ...
    'splitSeed','V','Y','V_bitmap','Y_bitmap');

% movefile replaces the previous version only after the save has finished.
movefile(temporaryFile,savedModel,'f');

fprintf('\nTraining complete. Updated network saved to %s\n',savedModel);


% 6. TRAINING INPUTS

function [V,Y] = getInputVectors(customImage,trainingFolder,splitSeed)

    % dir finds files and ** searches every subfolder.
    files = dir(fullfile(trainingFolder,'**','*'));

    % cell reserves a place for each path. zeros reserves space for its digit.
    paths = cell(numel(files),1);
    labels = zeros(numel(files),1);
    M = 0;

    validExtensions = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'};

    for i = 1:numel(files)

        if files(i).isdir
            continue;
        end

        % Ignore files without a supported image extension.
        [~,~,extension] = fileparts(files(i).name);

        if ~ismember(lower(extension),validExtensions)
            continue;
        end

        % Use the immediate parent folder as the correct digit.
        [~,parentFolderName] = fileparts(files(i).folder);
        digit = str2double(parentFolderName);

        if ~ismember(digit,0:9)
            continue;
        end

        M = M + 1;
        paths{M} = fullfile(files(i).folder,files(i).name);
        labels(M) = digit;

    end

    % sort puts the images in the same order used by the original experiment.
    [paths,order] = sort(paths(1:M));
    labels = labels(order);

    % unique counts each different digit only once.
    if numel(unique(labels)) ~= 10
        error('The folder must contain all ten digit labels.');
    end

    if customImage

        if M ~= 15200
            error('Select the full original Bitmap folder containing 15,200 images.');
        end

        % Recreate the original validation selection without reading a separate CSV.
        valid = splitBitmap(labels,splitSeed);
        paths = paths(~valid);
        labels = labels(~valid);

    elseif M ~= 60000

        error('Select the MNIST training folder containing 60,000 images.');

    end

    M = numel(paths);
    V = zeros(784,M);
    Y = zeros(10,M);

    for i = 1:M

        % Store every image as one column and mark its correct digit.
        V(:,i) = imageToVector(paths{i},28,28,customImage);
        Y(labels(i)+1,i) = 1;

    end

end


function valid = splitBitmap(labels,seed)

    % RandStream repeats the original random split without changing the SGD choices.
    stream = RandStream('mt19937ar','Seed',seed);

    % accumarray counts the images of each digit. Reserve one fifth for validation.
    counts = accumarray(labels+1,1,[10 1]);
    quota = counts/5;
    take = floor(quota);

    % Give the leftover places to digits with the largest fractional remainders.
    [~,ord] = sort(quota-take,'descend');
    extra = round(numel(labels)/5)-sum(take);
    take(ord(1:extra)) = take(ord(1:extra))+1;

    % false starts with no images reserved.
    valid = false(size(labels));

    for d = 0:9

        % find locates each digit. randperm chooses different images without repeats.
        ix = find(labels==d);
        valid(ix(randperm(stream,numel(ix),take(d+1)))) = true;

    end

end


% 7. IMAGE PREPROCESSING

function v = imageToVector(fullFileName,imageRows,imageColumns,customImage)

    % By default, use the original image processing procedure
    % nargin counts how many inputs were provided to the function
    if nargin < 4

        customImage = false;

    end

    % Read image from file
    % `imread` reads the normal image, color map, and transparency information.
    [img,map,alpha] = imread(fullFileName);


    % If the image uses a color map, convert it to grayscale
    if ~isempty(map)

        img = ind2gray(img,map);

    % If the image is RGB/color, convert it to grayscale
    elseif ndims(img) == 3

        img = rgb2gray(img);

    end


    % Convert image values into decimal values between 0 and 1
    img = im2double(img);


    % Some of our PNG files store the actual digit shape in the
    % transparency (alpha) channel instead of the normal image values.
    % If the normal image is completely black, use alpha instead.
    if max(img(:)) == 0 && ~isempty(alpha)

        img = im2double(alpha);

    end

    % If most of the image is white, reverse its brightness values
    % median gives the middle brightness after sorting the pixels.
    if median(img(:)) > 0.5

        img = 1 - img;

    end

    % Improve the formatting of custom digit images
    if customImage && ~isequal(size(img),[imageRows imageColumns])

        % Find the brightest pixel
        brightestPixel = max(img(:));

        % Stop if the image is completely blank
        if brightestPixel == 0

            error('The selected image is blank.');

        end


        % Find the rows and columns containing the digit
        % Ignore pixels below 10% of the maximum brightness
        [rows,columns] = find(img > 0.1 * brightestPixel);


        % Crop away the unnecessary background surrounding the digit
        img = img(min(rows):max(rows), ...
            min(columns):max(columns));


        % Determine the current height and width of the digit
        [height,width] = size(img);


        % Calculate how much to shrink the digit
        % so its longest side becomes 20 pixels
        scale = 20 / max(height,width);


        % Resize the digit while preserving its proportions
        % round chooses whole pixels and max keeps each side at least one pixel.
        newHeight = max(1,round(height * scale));
        newWidth = max(1,round(width * scale));

        img = imresize(img,[newHeight newWidth]);


        % Normalize the brightness of the digit
        if max(img(:)) > 0

            img = img / max(img(:));

        end


        % Create a completely black 28-by-28 image
        centeredImage = zeros(imageRows,imageColumns);


        % Calculate where the digit should be placed
        % so that it appears in the middle of the image
        % floor rounds down so the placement starts on a whole pixel.
        startRow = floor((imageRows-newHeight)/2) + 1;
        startColumn = floor((imageColumns-newWidth)/2) + 1;


        % Place the digit in the center of the black image
        centeredImage(startRow:startRow+newHeight-1, ...
            startColumn:startColumn+newWidth-1) = img;


        % Convert the centered image into a column vector
        v = centeredImage(:);


        % Exit the function because image processing is complete
        return;

    end

    % Make every image the same size
    img = imresize(img,[imageRows imageColumns]);


    % Turn the 28-by-28 image into one long column vector
    v = img(:);

end


% 8. DATA AUGMENTATION

function v = augmentImage(v)

    % Convert 784x1 vector back into a 28x28 image
    originalImage = reshape(v,28,28);


    % ---------------------------------------------------------
    % 1. DETERMINE STRENGTH OF IMAGE MANIPULATION
    % ---------------------------------------------------------

    % 35% chance of performing stronger image manipulations
    if rand < 0.35

        maxAngle = 18;
        maxShift = 3;
        minScale = 0.78;
        maxScale = 1.15;
        maxShear = 0.25;
        maxDeformation = 1.5;

    else

        maxAngle = 8;
        maxShift = 2;
        minScale = 0.90;
        maxScale = 1.08;
        maxShear = 0.10;
        maxDeformation = 0.7;

    end


    % ---------------------------------------------------------
    % 2. RANDOM ROTATION
    % ---------------------------------------------------------

    % Random angle between -maxAngle and +maxAngle
    angle = -maxAngle + 2*maxAngle*rand;

    % Convert degrees to radians
    theta = angle*pi/180;

    % Rotation matrix
    R = [cos(theta) -sin(theta);
         sin(theta)  cos(theta)];


    % ---------------------------------------------------------
    % 3. RANDOM SCALING AND STRETCHING
    % ---------------------------------------------------------

    % Random horizontal scaling
    scaleX = minScale + (maxScale-minScale)*rand;

    % Random vertical scaling
    scaleY = minScale + (maxScale-minScale)*rand;


    % ---------------------------------------------------------
    % 4. RANDOM SHEARING
    % ---------------------------------------------------------

    shear = -maxShear + 2*maxShear*rand;

    % Scaling and shearing matrix
    S = [scaleX shear*scaleY;
         0      scaleY];


    % ---------------------------------------------------------
    % 5. RANDOM TRANSLATION
    % ---------------------------------------------------------

    % Random horizontal and vertical movement
    shiftX = randi([-maxShift,maxShift]);
    shiftY = randi([-maxShift,maxShift]);


    % ---------------------------------------------------------
    % 6. COMBINE THE GEOMETRIC TRANSFORMATIONS
    % ---------------------------------------------------------

    % Create the combined transformation matrix
    T = R*S;

    % Create coordinates corresponding to every image pixel
    % meshgrid makes a table of horizontal and vertical pixel positions.
    [X,Y] = meshgrid(1:28,1:28);

    % Center of the image
    center = 14.5;

    % Determine where each output pixel originally came from
    % The backslash solves for the old position before rotation and stretching.
    coordinates = T \ [ ...
        X(:).' - center - shiftX;
        Y(:).' - center - shiftY];

    X_new = reshape(coordinates(1,:),28,28) + center;
    Y_new = reshape(coordinates(2,:),28,28) + center;


    % ---------------------------------------------------------
    % 7. RANDOM ELASTIC DEFORMATION
    % ---------------------------------------------------------

    % 40% chance of slightly bending the digit
    if rand < 0.40

        % Create a small grid of random movements
        displacementX = ...
            maxDeformation*(2*rand(4,4)-1);

        displacementY = ...
            maxDeformation*(2*rand(4,4)-1);

        % Coordinates of the smaller grid
        % linspace chooses four evenly spaced points from 1 through 28.
        coarseGrid = linspace(1,28,4);

        % Gradually spread these movements across the image
        % interp2 estimates the movement between nearby grid points.
        displacementX = interp2( ...
            coarseGrid,coarseGrid, ...
            displacementX,X,Y,'linear');

        displacementY = interp2( ...
            coarseGrid,coarseGrid, ...
            displacementY,X,Y,'linear');

        X_new = X_new + displacementX;
        Y_new = Y_new + displacementY;

    end


    % ---------------------------------------------------------
    % 8. CREATE THE TRANSFORMED IMAGE
    % ---------------------------------------------------------

    % Calculate grayscale values at the transformed coordinates
    % Pixels outside the original image become black (0)
    img = interp2( ...
        1:28,1:28,originalImage, ...
        X_new,Y_new,'linear',0);


    % If too much of the digit disappears, use original image
    if sum(img(:)) < 0.5*sum(originalImage(:))

        img = originalImage;

    end


    % ---------------------------------------------------------
    % 9. RANDOM STROKE THICKNESS
    % ---------------------------------------------------------

    thicknessChoice = rand;

    if thicknessChoice < 0.35

        % Surround the image with a border of zeros
        paddedImage = zeros(30,30);
        paddedImage(2:29,2:29) = img;

        % Collect each pixel and its four neighboring pixels
        % cat stacks five images so we can compare neighboring brightness values.
        neighbors = cat(3, ...
            img, ...
            paddedImage(1:28,2:29), ...
            paddedImage(3:30,2:29), ...
            paddedImage(2:29,1:28), ...
            paddedImage(2:29,3:30));

        % Determine how strongly to change the stroke thickness
        strength = 0.3 + 0.3*rand;

        if thicknessChoice < 0.20

            % Thicken the digit
            thickerImage = max(neighbors,[],3);

            img = (1-strength)*img ...
                + strength*thickerImage;

        else

            % Thin the digit
            thinnerImage = min(neighbors,[],3);

            img = (1-strength)*img ...
                + strength*thinnerImage;

        end

    end


    % ---------------------------------------------------------
    % 10. RANDOM BRIGHTNESS AND CONTRAST
    % ---------------------------------------------------------

    brightness = 0.65 + 0.50*rand;

    gamma = 0.7 + 0.7*rand;

    % Keep negative resampling values out of fractional powers.
    img = min(max(img,0),1);
    % .^ applies the power to each pixel separately to change contrast.
    img = brightness*img.^gamma;


    % ---------------------------------------------------------
    % 11. RANDOM IMAGE NOISE
    % ---------------------------------------------------------

    % 25% chance of adding small random pixel disturbances
    if rand < 0.25

        % randn creates small random brightness changes around zero.
        img = img + 0.015*randn(28,28);

    end


    % ---------------------------------------------------------
    % 12. FINAL IMAGE VECTOR
    % ---------------------------------------------------------

    % Ensure all grayscale values remain between 0 and 1
    img = min(max(img,0),1);

    % Convert the manipulated image back into a 784x1 vector
    v = img(:);

end


% 9. STOCHASTIC GRADIENT DESCENT

function [A,b,C,selectedExample] = stochasticGradientDescent( ...
    V, Y, A, b, C, mu, numHiddenLayers)


    % Number of training examples
    M = size(V,2);


    % Randomly select one training example
    % `randi(M)` randomly chooses one whole number from 1 through M, selecting one training example for this SGD step.
    selectedExample = randi(M);


    % Selected input
    v = V(:,selectedExample);

    % Corresponding desired output
    y = Y(:,selectedExample);


    % ---------------------------------------------------------
    % DATA AUGMENTATION
    % ---------------------------------------------------------

    % 75% chance of randomly manipulating the selected image
    if rand < 0.75

       v = augmentImage(v);

    end


    % ---------------------------------------------------------
    % FORWARD PASS
    % ---------------------------------------------------------


    % Create cell arrays to store z and h for every hidden layer
    %
    % We need to save these because backpropagation will need
    % them later.

    % cell creates separate spaces for the values from each layer.
    z = cell(1,numHiddenLayers);

    h = cell(1,numHiddenLayers);


    % Start with the original input vector
    currentInput = v;


    % Move forward through every hidden layer
    for layer = 1:numHiddenLayers

        % Calculate z for current hidden layer
        z{layer} = A{layer}*currentInput + b{layer};


        % Apply ReLU
        % .* multiplies matching elements, keeping only the positive values.
        h{layer} = z{layer} .* (z{layer} > 0);


        % The output of this layer becomes the input
        % to the next layer
        currentInput = h{layer};

    end


    % Output layer
    w = C*h{numHiddenLayers};



    % ---------------------------------------------------------
    % BACKPROPAGATION
    % ---------------------------------------------------------


    % Derivative of loss with respect to output
    dL_dw = w - y;


    % Gradient of output matrix C
    % `.'` transposes a vector/matrix (rows become columns or vice versa) without complex conjugation.
    dL_dC = dL_dw * h{numHiddenLayers}.';


    % Begin moving backward from the output layer
    dL_dh = C.' * dL_dw;


    % Create cell arrays to store gradients for every
    % A matrix and b vector
    dL_dA = cell(1,numHiddenLayers);

    dL_db = cell(1,numHiddenLayers);


    % Move backward through the hidden layers
    % `:-1:` means count backward by 1, so backpropagation moves from the last hidden layer toward the first.
    for layer = numHiddenLayers:-1:1


        % ReLU derivative
        ReLUprime_z = (z{layer} > 0);


        % Gradient with respect to z
        dL_dz = dL_dh .* ReLUprime_z;


        % Determine what originally entered this layer
        if layer == 1

            previous_h = v;

        else

            previous_h = h{layer-1};

        end


        % Gradients for current A matrix and b vector
        dL_dA{layer} = dL_dz * previous_h.';

        dL_db{layer} = dL_dz;


        % If there is another hidden layer behind us,
        % continue propagating the gradient backward
        if layer > 1

            dL_dh = A{layer}.' * dL_dz;

        end

    end



    % ---------------------------------------------------------
    % PARAMETER UPDATE
    % ---------------------------------------------------------


    % Update output matrix
    C = C - mu*dL_dC;


    % Automatically update every hidden-layer A matrix
    % and b vector
    for layer = 1:numHiddenLayers

        A{layer} = A{layer} - mu*dL_dA{layer};

        b{layer} = b{layer} - mu*dL_db{layer};

    end

end


% 10. IDENTIFY A NEW DIGIT

function v = getTestImageVector()

    % Ask user to select one new digit image
    % `uigetfile` opens a file picker and returns the selected file name and folder path.
    [fileName,pathName] = uigetfile( ...
        {'*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff', 'Image Files'}, ...
        'Select a digit image for the trained network to identify');

    if isequal(fileName,0)

        error('No test image was selected.');

    end


    % Must use the exact same image dimensions used for training
    imageRows = 28;
    imageColumns = 28;


    % Convert test image into a vector using the exact same
    % procedure used for the training images
    v = imageToVector( ...
        fullfile(pathName,fileName), ...
        imageRows,imageColumns,true);

end


function [w,predictedDigit] = identifyDigit(v,A,b,C,numHiddenLayers)

    % Begin with test-image vector
    h = v;


    % Send image through every hidden layer
    for layer = 1:numHiddenLayers

        z = A{layer}*h + b{layer};

        h = z .* (z > 0);

    end


    % Final output vector
    w = C*h;


    % Find position containing largest output value
    % `max` finds the largest value; `~` discards that value and we keep only its position/index.
    [~,predictedIndex] = max(w);

    % MATLAB position 1 corresponds to digit 0
    predictedDigit = predictedIndex - 1;

end


% 11. CHECK THE NETWORK PARAMETERS

function checkModel(A,b,C)

    % Stack every weight matrix and bias vector in one list of cells.
    parameters = [A(:); b(:); {C}];

    % numel counts the entries in the list.
    for i = 1:numel(parameters)

        weights = parameters{i};

        % isreal checks for imaginary numbers. (:) lets us check every value.
        if ~isreal(weights) || ~all(isfinite(weights(:)))

            error('The network contains complex or invalid numbers. Training cannot continue.');

        end

    end

end
