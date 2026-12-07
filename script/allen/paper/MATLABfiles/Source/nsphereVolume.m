function [volume] = nsphereVolume(n,radius)

volume=pi^(n/2).*(1/gamma(n/2+1)).*radius.^n;


end