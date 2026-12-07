function [ConstantParameters,ConstantParameterValues] = ParametersToVary(m1)

k=1;




%%%% get a list of the repeated assignments, to exclude. Fix Dep also
%%%% reorders the model to be compatible with 2010b

[~,~,Rulenames,~,m1] = FixDep(m1);

%Rulenames=m1.rules;
%%%% load a list of parameter names that I don't want to vary

%load('Exclude.mat')

%%% Add these to the Repeated Assignment which it makes no sense to vary
%Rulenames=[Rulenames ; Exclude_from_Fit_list];


AllParameters=sbioselect(m1.parameters);

for i=1:numel(AllParameters)
    
      check(i)=0;
      
      
   TempName=AllParameters(i).Name;
    
   %%%%%%%%%
   %%% Check if rule exist, or is on the no fly list
   
   for j=1:numel(Rulenames)
     
   Out=strcmp(Rulenames(j), TempName);
  
   if Out==1
     check(i)=check(i)+1;  
   end
   end
    
   
   if check(i)==0
   ConstantParameters{k}=TempName;
   ConstantParameterValues(k)=AllParameters(i).Value;
   k=k+1;
   end
  
end


%%%tidy up

ConstantParameters=ConstantParameters';
ConstantParameterValues=ConstantParameterValues';

%%%remove irrelevant parameters
zeroPs=ConstantParameterValues==0;
ConstantParameters=ConstantParameters(~zeroPs);
ConstantParameterValues=ConstantParameterValues(~zeroPs);



end

