
function [selected,hist_score,hist_mu,hist_std, ProbabilityofInclusion,sf]= prevalence_select_func(mu,sigma,VPs)

%rng default;

%addpath('/Users/allenr19/Documents/MATLAB/ModSA13a')


NumOfVPs=numel(VPs(:,1)); 


% set bounds for VPs

dim=numel(mu);

mu1=repmat(mu,NumOfVPs,1);



%% generate test data 
%for real data will need individual data, or infer distribution using known 
% distr. and cross-correlations. Assumining multi-variate normal for now.



issymmetric(sigma);  %check symmetry
[~,posdef] = chol(sigma); % check positive definite



sigmaVPs=repmat(diag(sigma)',NumOfVPs,1);



VPs=(VPs-mu1)./sigmaVPs.^0.5;

% for real individual level data could use KDtree algorithm below to
% estimate PDF (might need 1000s of points...

%{
Mdl = KDTreeSearcher(r,'BucketSize',1);


NumPoints=10;
[IDX,D] = knnsearch(Mdl,VPs,'K',NumPoints);
BallVolume= nsphereVolume(dim,max(D'));

Density=((NumPoints)./BallVolume);

%%% Normalize
Density=Density/numel(r);
%}

Density = mvnpdf(VPs.*sigmaVPs.^0.5+mu1,mu,sigma);


selectedsum=zeros(NumOfVPs,1);

%% select VPs
Npts=5;
VPtree = KDTreeSearcher(VPs,'BucketSize',1);
[IDX,DVPs] = knnsearch(VPtree,VPs,'K',Npts);  %assumes non-identical VPs

max(DVPs);
%Density=((NumPoints)./BallVolume);
BallVolume2= nsphereVolume(dim,max(DVPs'));
Density2=Npts./BallVolume2;

ProbabilityofInclusion=(Density)./Density2';
max(ProbabilityofInclusion)

%%%
%{
fopt=@(p) OptimizeVPgeneration1p(p,ProbabilityofInclusion,VPs);

lower2=log(NumOfVPs/1000);
upper2=log(NumOfVPs/50);

options = optimset('Algorithm','sqp','MaxIter',1500,'Display','Iter','TolX',1e-20,'TolFun',1e-10,'MaxFunEvals',50000);
[X,FVAL] = fmincon(fopt,log(NumOfVPs/100),[],[],[],[],lower2,upper2,[],options);

%[hist_score,selected]=OptimizeVPgeneration1p(X,ProbabilityofInclusion,VPs);

options = optimoptions(@fmincon,'Algorithm','sqp','MaxIter',1500,'Display','Iter');

 options=saoptimset2('TolFun',1e-15,'ReannealInterval',50000,'InitialTemperature',500,'MaxIter',500,'Display','Iter','PlotFcns',{@saplotbestx2,...
        @saplotbestf2,@saplotx2,@saplotf2},'TemperatureFcn',@temperatureboltz2,'AnnealingFcn', @annealingboltzNew,'AcceptanceFcn',@acceptancesa2);
      
   [k,Score_V] = simulannealbnd2(fopt,log(median(ProbabilityofInclusion)),lower2,upper2,options);

%}

runs=10;
fopt=@(p) OptimizeVPgeneration(p,ProbabilityofInclusion,VPs,runs);
%NumOfVPs
maxsf=1/max(ProbabilityofInclusion);

lower2=[0];
upper2=[log10(10*maxsf)]; % conservative





%options = optimoptions(@fmincon,'Algorithm','sqp','MaxIter',1500,'Display','Iter');
%'PlotFcns',{@saplotbestx2,@saplotbestf2,@saplotx2,@saplotf2},
 options=saoptimset('TolFun',1e-15,'ReannealInterval',50000,'InitialTemperature',0.5,'MaxIter',1000,'Display','Iter','TemperatureFcn',@temperatureboltz,'AnnealingFcn', @annealingboltz,'AcceptanceFcn',@acceptancesa);
 %   options=saoptimset('TolFun',1e-15,'ReannealInterval',50000,'InitialTemperature',1,'MaxIter',1000,'TemperatureFcn',@temperatureboltz,'AnnealingFcn', @annealingboltz,'AcceptanceFcn',@acceptancesa);   
    
    
   [k,Score_V] = simulannealbnd(fopt,log10(maxsf),lower2,upper2,options);

sf=10.^k(1);
 %{
 A=linspace(0,1,40);
 B=linspace(0,50,20);
 hist_score=100*ones(numel(A),numel(B));
 bestindex=[1,1];
 bestsofar=100;
 for i=1:numel(A)
     for j=1:numel(B)
         kEx(2)=A(i);
         kEx(1)=B(j);
 [hist_score(i,j),selected,pOut]=OptimizeVPgeneration(kEx,ProbabilityofInclusion,VPs);
if hist_score(i,j)<bestsofar
    bestindex=[i,j];
    bestsofar=hist_score(i,j);
end
bestsofar
     end
 end
 kEx=[B(bestindex(2)),A(bestindex(1)),];
 k=kEx;
 
 %}
   %}
   
   % pick the best one

Ntests=100;
%{
   for i=1:Ntests
  [hist_score_temp,selected_temp]= OptimizeVPgeneration(k,ProbabilityofInclusion,VPs,1);
 if hist_score_temp < hist_score
 hist_score=hist_score_temp;
 selected=selected_temp;
 end
   end
  %}

hist_score_temp=zeros(Ntests,1);
selected_temp=zeros(NumOfVPs,Ntests);
   for i=1:Ntests
  [hist_score_temp(i),selected_temp(:,i)]= OptimizeVPgeneration(k,ProbabilityofInclusion,VPs,1);
  
 
   end
  
 [hist_score,I]=min(hist_score_temp);

 selected=logical(selected_temp(:,I));
 
hist_mu=nanmean(hist_score_temp);
hist_std=nanstd(hist_score_temp);

   samplesize=sum(selected);

r = mvnrnd(mu,sigma,samplesize); % sample distribution
mu2=repmat(mu,samplesize,1);

sigma2=repmat(diag(sigma)',samplesize,1);

r=(r-mu2)./sigma2.^0.5; % normalize for consistency

  %save('prevelance_selection_results')
  [n1,X1]=hist(r(:,1),20);
  [n2,X2]=hist(r(:,2),20);
  [n3,X3]=hist(r(:,2),20);

  %{
figure

% Goal
subplot(3,5,1)
hist(r(:,1),20);
set(gca,'xlim',[-5 5]);
subplot(3,5,2)
hist(r(:,2),20);
set(gca,'xlim',[-5 5]);
subplot(3,5,3)
hist(r(:,3),20);
set(gca,'xlim',[-5 5]);
subplot(3,5,4)
scatter(r(:,1),r(:,3))
set(gca,'xlim',[-3 3]);
set(gca,'ylim',[-4 4]);
subplot(3,5,5)
scatter(r(:,2),r(:,3))
set(gca,'xlim',[-3 3]);
set(gca,'ylim',[-4 4]);


% Initial
subplot(3,5,6)
hist(VPs(:,1),20);
set(gca,'xlim',[-5 5]);
subplot(3,5,7)
hist(VPs(:,2),20);
set(gca,'xlim',[-5 5]);
subplot(3,5,8)
hist(VPs(:,3),20);
set(gca,'xlim',[-5 5]);
subplot(3,5,9)
scatter(VPs(:,1),VPs(:,3))
set(gca,'xlim',[-3 3]);
subplot(3,5,10)
scatter(VPs(:,2),VPs(:,3))
set(gca,'xlim',[-5 5]);


% Final
subplot(3,5,11)
hist(VPs(selected,1),X1);
set(gca,'xlim',[-5 5]);
subplot(3,5,12)
hist(VPs(selected,2),X2);
set(gca,'xlim',[-5 5]);
subplot(3,5,13)
hist(VPs(selected,3),X3);
set(gca,'xlim',[-5 5]);
subplot(3,5,14)
scatter(VPs(selected,1),VPs(selected,3))
set(gca,'xlim',[-3 3]);
set(gca,'ylim',[-4 4]);
subplot(3,5,15)
scatter(VPs(selected,2),VPs(selected,3))
set(gca,'xlim',[-3 3]);
set(gca,'ylim',[-4 4]);
figure(gcf);

%}

end
