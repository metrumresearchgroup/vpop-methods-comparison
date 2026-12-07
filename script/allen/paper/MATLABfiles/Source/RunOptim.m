function [ ScoreFinal,t1,x1] = RunOptim(p,ConstantParameters,VPmodel,t_baseline,x_baseline,C,FitIndices,RangeSS,SteadyStateFlag)



ScoreFinal=0;
p=10.^p;

%%%% I. Create New Variant
NewP2=addvariant(VPmodel,'NewP2');

%%%% II. Add passed parameters to variant
for i=1:numel(p)
addcontent(NewP2,{'parameter',ConstantParameters{i},'Value',p(i)})
end


%Acceptable Range for dynamic fitting- this defines
%how close the virtual patients need to be to the mean for each species
%variable

Range_fold=[1 1 1 1 1 1 1 1 1];



%%%%%%%%% III simulate

%%%%%%%% Use try, but with no catch - may fail due to integration issues. If integration fails, assume
%%%%%%%% something bad has happened and we don't want that VP i.e. score
%%%%%%%% highly (by 'highly' I mean score larger than all atoms in the
%%%%%%%% universe). 

try
    
[t1,x1] = sbiosimulate(VPmodel,C,NewP2);



for i=1:numel(FitIndices)
    
%%% IV. Score Results
if SteadyStateFlag==0
   Temp= ScoreModel(t_baseline(:),x_baseline(:,FitIndices(i)),t1(:),x1(:,FitIndices(i)),Range_fold(i));
   ScoreFinal=ScoreFinal+Temp;
end
    

end

if sum(SteadyStateFlag>0)
    Temp= ScoreModelSS(x_baseline(end,:),x1(end,:),RangeSS,SteadyStateFlag);
    ScoreFinal=ScoreFinal+Temp;
end

catch
    
    ScoreFinal=1e256;
end


%%%% delete the last variant that was added to the model - need to do this
%%%% to keep things organized
%%%% V. Delete Variant

delete(VPmodel.variant(numel(VPmodel.variant)))

end

