clear all

addpath('Results')
addpath('Source');

%Step 1.  Generate Plausible Patients
    % Call GenerateVPs.m function which executes the generation of
    % 'Plausible Patients'

% Step 2. Analyze Plausible Patients

    % Extract the information to constrain against NHANES data set
    
%Step 3. Select the virtual population based on the NHANES data distribution for LDLC, HDLC and TC
    % Note, the file will display iterations indicating convergence of the
    % method. The f(x) value printed is the average K-S test score between
    % univariate comparison with data. Anything around 0.1 is typically a
    % very good fit
    
% Increase these for anything other than a test run. Total number of
% plausible patients will be simsperbatch*numofbatches. Aim for at least >
% 10,000 for this problem.

simsperbatch=50;
numofbatches=8;


% Step 1.  Generate Plausible Patients

for i=1:numofbatches
batchname=strcat('My_Model_VPs',num2str(i));

%if i>8
    %wait(Job(i-8))
    Job(i)=batch('GenerateVPs',0,{batchname,simsperbatch});
%else
   % Job(i)=batch('GenerateVPs',0,{batchname,simsperbatch});
%end

end

% Step 2. Analyze Plausible Patients

for i=1:numofbatches
wait(Job(i));
end
[DYDT,FinalPts,Pfinal,Jobs]=get_and_distribute_VPs(numofbatches);

VPChar(:,1)=FinalPts(:,5)+FinalPts(:,6); %HDL
VPChar(:,2)=FinalPts(:,9); % LDL
VPChar(:,3)=FinalPts(:,7)+FinalPts(:,5)+FinalPts(:,6); %TC

% Unit conversion to match NHANES
VPChar=VPChar/2.79;
VPChar=VPChar*38.66;

%NHANES Log-Normal Fit - see correlate_NHANES_chol.m

mu = [3.9442,    4.6424,    5.1976];
sigma = [0.0674,    0.0066,    0.0160; 0.0066,    0.1133,    0.0685; 0.0160,    0.0685,    0.0495];


%Step 3. Select the virtual population based on the NHANES data
%distribution

[selection,~,~,~,ProbInclude,betaS]= prevalence_select_func(mu,sigma,log(VPChar));

%example: generate new selection, and evaluate how good this selection is

[gof,newselection]= OptimizeVPgeneration(betaS,ProbInclude,log(VPChar),1);

matfile = fullfile('Results', 'tempWorkspace.mat');
save(matfile)

%Plot Paper Data - note, clears work space and closes figures. If you want
%to plot the latest data generated edit getVPsPlotFit.m file to load 'tempWorkspace'.
%Otherwise load paper data 'Results_All_Paper.mat'

getVPsPlotFits