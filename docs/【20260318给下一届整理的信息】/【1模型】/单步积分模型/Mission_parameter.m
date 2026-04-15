function Mission_parameter()

    global R0 g0 V_scale t_scale 
    global Sref m 

    

    %% 物理常数
    R0 = 6371000;              % 地球半径，单位为:米
    g0 = 9.80665;              % 标准重力加速度(地球表面重力加速度)，单位为：米/秒平方
    V_scale = sqrt(g0*R0);     % 无量纲参考速度 m/s
    t_scale = sqrt(R0/g0);     % 无量纲参考时间 s

    %% 飞行器参数
    Sref = 0.484;               % 飞行器参考面积 m^2
    m    = 907;                  % 飞行器质量 kg

end
