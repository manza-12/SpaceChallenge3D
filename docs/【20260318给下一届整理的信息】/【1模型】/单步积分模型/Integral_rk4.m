function [Y]=Integral_rk4(Rightfun,t0,y0,h,control)
    global R0  V_scale  g0
    global Sref m
    y=y0;
    n=length(y0);
    t=t0;
    tf = t+h;
    
    k=length(t0:h:tf);
    z=zeros(k,n);
    a(1)=h/2;a(2)=a(1);a(3)=h;a(4)=h;


    x = y0;
    [Dens,Vs]=Atmosphere_density((x(1)-1)*R0,1);
    V=x(4)*V_scale;
    Alpha =control(1)*180/pi;
    [CL,CD] = aero_coefficient(Alpha,V,Vs);    %升力和阻力系数
    Lift=Dens.*(x(4)*V_scale).^2*Sref.*CL/(2*m*g0);
    Drag=Dens.*(x(4)*V_scale).^2*Sref.*CD/(2*m*g0);

    nu0 = control(2);
    g = g0*(1/x(1))^2;
    
    for i=1:n   z( (i-1)*k+1 ) = y(i);  end
    
    for l=1:(k-1)
        
        [d]=Rightfun(y,nu0,Lift,Drag,g);
        for i=1:n    b(i)=y(i);  end
        for j=1:3
            for i=1:n
                y(i)=z((i-1)*k+l)+a(j)*d(i);
                b(i)=b(i)+a(j+1)*d(i)/3;
            end
            tt=t+a(j);
            [d]=Rightfun(y,nu0,Lift,Drag,g);
        end
        for i=1:n
            y(i)=b(i)+h*d(i)/6;
            z((i-1)*k+l+1)=y(i);
        end
        t=t+h;
    end

    Y=z;



