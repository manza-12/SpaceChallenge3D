function [dx]=Rightfun(x,nu,Lift,Drag,g)
%不考虑地球自转
    global  g0

    dx=zeros(6,1);
 %% 新模型
    dx(1) = x(4)*sin(x(5));
    dx(2) = x(4)*cos(x(5))*cos(x(6))/x(1)/cos(x(3));
    dx(3) = x(4)*cos(x(5))*sin(x(6))/x(1);
    dx(4) = -Drag-sin(x(5))*g/g0 ;
    dx(5) = 1/x(4)*Lift*cos(nu) + x(4)*cos(x(5))/x(1)-g/g0*cos(x(5))/x(4); 
    dx(6) = 1/x(4)*( Lift*sin(nu)/cos(x(5)) - x(4)^2/x(1)*cos(x(5))*cos(x(6))*tan(x(3)) ); 

end






