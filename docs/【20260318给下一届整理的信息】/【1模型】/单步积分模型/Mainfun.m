%% 轨迹规划——终端速度最大化
clear;clc;
close all;

%% 参数设置
global R0 V_scale t_scale 
Mission_parameter();

R_ini = 6391000;
lambda_ini = -2.6367193410032161;
V_ini = 1000;
phi_ini = -0.08145626151982735;
% R_ini = 6431000;
% lambda_ini = -2.6367193410032161;
% V_ini = 5000;
% phi_ini = -0.08145626151982735;
theta_ini= 0.0;     
sigma_ini= 0.0;   
% sigma_ini= 0.0; 
y0=[R_ini/R0 lambda_ini phi_ini V_ini/V_scale theta_ini sigma_ini];
t= 0;
t_h = 1/t_scale;
t_h2 = 1;
nu = 0.2;
alpha = 0.2;
control = [alpha,nu];
[Y1] = Integral_rk4(@Rightfun,t,y0,t_h,control);
Y1(2,1) =  Y1(2,1)*R0;
Y1(2,4) =  Y1(2,4)*V_scale;

