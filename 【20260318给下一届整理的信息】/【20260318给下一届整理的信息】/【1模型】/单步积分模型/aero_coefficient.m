function [CL,CD]=aero_coefficient(alpha,v,Vs)

Ma = v/Vs;
    alpha_points = [10, 15, 20];
    ma_points = [3.5, 5, 8, 10, 15, 20, 23];

    cl_matrx = [
        0.4500, 0.4250, 0.4000, 0.3800, 0.3700, 0.3600, 0.3500
        0.7400, 0.7000, 0.6700, 0.6300, 0.6000, 0.5700, 0.5570
        1.0500, 1.0000, 0.9500, 0.9000, 0.8500, 0.8000, 0.7800
    ];

    cd_matrx = [
        0.2045, 0.1700, 0.1290, 0.1090, 0.1090, 0.1090, 0.1090
        0.2960, 0.2630, 0.2240, 0.1970, 0.1950, 0.1920, 0.1920
        0.4770, 0.4230, 0.3540, 0.3100, 0.3050, 0.3000, 0.3000
    ];

    % 使用自定义插值函数支持外插
    CL = aero_interp(Ma, alpha, ma_points, alpha_points, cl_matrx);
    CD = aero_interp(Ma, alpha, ma_points, alpha_points, cd_matrx);
end

function result = aero_interp(ma, alpha, ma_points, alpha_points, data_matrix)

    % 定义边界值
    ma_boundary = 3.5;
    alpha_boundary = 10;
    
    ma_min = min(ma_points);
    ma_max = max(ma_points);
    alpha_min = min(alpha_points);
    alpha_max = max(alpha_points);
    
    % 情况1: ma < 3.5 且 alpha > 10 - 马赫数外插，攻角内插
    if ma < ma_boundary && alpha > alpha_boundary
        result = extrap_ma_interp_alpha(ma, alpha, ma_points, alpha_points, data_matrix);
    
    % 情况2: ma > 3.5 且 alpha < 10 - 马赫数内插，攻角外插  
    elseif ma > ma_boundary && alpha < alpha_boundary
        result = interp_ma_extrap_alpha(ma, alpha, ma_points, alpha_points, data_matrix);
    
    % 情况3: ma < 3.5 且 alpha < 10 - 先外插ma，再外插alpha
    elseif ma < ma_boundary && alpha < alpha_boundary
        result = extrap_ma_extrap_alpha(ma, alpha, ma_points, alpha_points, data_matrix);
    
    % 情况4: 其他情况使用常规二维插值
    else
        [MA, ALPHA] = meshgrid(ma_points, alpha_points);
        result = interp2(MA, ALPHA, data_matrix, ma, alpha, 'linear');
    end
end

function result = extrap_ma_interp_alpha(ma, alpha, ma_points, alpha_points, data_matrix)
% 马赫数外插，攻角内插

    % 在攻角方向内插
    alpha_values = zeros(1, length(ma_points));
    for i = 1:length(ma_points)
        % 对每个马赫数，在攻角方向进行一维插值
        alpha_values(i) = interp1(alpha_points, data_matrix(:, i), alpha, 'linear');
    end
    
    % 在马赫数方向进行线性外插
    if length(ma_points) >= 2
        % 使用最小的两个马赫数点进行外插
        p = polyfit(ma_points(1:2), alpha_values(1:2), 1);
        result = polyval(p, ma);
    else
        error('需要至少2个马赫数网格点进行外插');
    end
end

function result = interp_ma_extrap_alpha(ma, alpha, ma_points, alpha_points, data_matrix)
% 马赫数内插，攻角外插

    % 在马赫数方向内插
    ma_values = zeros(1, length(alpha_points));
    for i = 1:length(alpha_points)
        % 对每个攻角，在马赫数方向进行一维插值
        ma_values(i) = interp1(ma_points, data_matrix(i, :), ma, 'linear');
    end
    
    % 在攻角方向进行线性外插
    if length(alpha_points) >= 2
        % 使用最小的两个攻角点进行外插
        p = polyfit(alpha_points(1:2), ma_values(1:2), 1);
        result = polyval(p, alpha);
    else
        error('需要至少2个攻角网格点进行外插');
    end
end

function result = extrap_ma_extrap_alpha(ma, alpha, ma_points, alpha_points, data_matrix)
% 先外插马赫数，再外插攻角

    % 第一步: 在马赫数方向外插，得到一系列攻角对应的值
    extrap_alpha_values = zeros(1, length(alpha_points));
    
    for i = 1:length(alpha_points)
        % 对当前攻角，在马赫数方向进行线性外插
        if length(ma_points) >= 2
            p_ma = polyfit(ma_points(1:2), data_matrix(i, 1:2), 1);
            extrap_alpha_values(i) = polyval(p_ma, ma);
        else
            error('需要至少2个马赫数网格点进行外插');
        end
    end
    
    % 第二步: 在攻角方向进行线性外插
    if length(alpha_points) >= 2
        p_alpha = polyfit(alpha_points(1:2), extrap_alpha_values(1:2), 1);
        result = polyval(p_alpha, alpha);
    else
        error('需要至少2个攻角网格点进行外插');
    end
end