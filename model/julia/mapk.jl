function mapkQSP!(du, u, p, t)

    # cmt (17)
    @unpack TD1, CELLS, FB1, FB2, FB3, FB4, RTK1i_blood, RAFi_gut, RAFi_blood, MEKi_gut, 
    MEKi_blood, ERKi_gut, ERKi_blood, AKTi_gut, AKTi_blood, MEKi_V3, RTK1i_gut   = u

    # params (103)
    @unpack RASb, RASt, k1, tau1, k3, tau3, MEKt, MEKb, k2, tau2, ERKb, ERKt, k4, kFB1, 
    tauFB1, tau4, S6b, S6t, k6, tau6, k5, tau5, Vmax, dmax, kg, taug, umax, wOR, 
    AKTb, AKTt, k8, tau8, PI3Kb, PI3Kt, k7, tau7, ki1, taui1, ki2, taui2, kFB2, 
    tauFB2, kFB3, ki4, tauFB3, taui4, BRAFb, BRAFt, CRAFb, CRAFt, ki3, taui3, G13, 
    G23, RTK2b, RTK2t, ki5, taui5, G14, RTK1b, RTK1t, kFB4, tauFB4, G24, F1, V1, ka1, 
    ke1, p1, G33, G34, RTK3b, F2, V2, ka2, ke2, F3, V3, ka3, ke3, p2, p3, F4, V4, ka4, 
    ke4 , p4, wRAS, RTK3t, F5, V5, ka5, ke5, p5, r4, r2, r3, r1, q2, V3b, r5, Gdusp, 
    Gspry  = p

    # rules (21)
    RTK1i_C = RTK1i_blood / V1
    RAFi_C  = RAFi_blood / V2
    MEKi_C  = MEKi_blood / V3
    ERKi_C  = ERKi_blood / V4
    AKTi_C  = AKTi_blood / V5
    RTK1i   = p1 * RTK1i_C
    RAFi    = p2 * RAFi_C
    MEKi    = p3 * MEKi_C
    ERKi    = p4 * ERKi_C
    AKTi    = p5 * AKTi_C
    RTK1    = (RTK1b + (RTK1t - RTK1b) * (1 - G13 * HillEQ(FB3, kFB3, tauFB3)) * (1 - G14 * HillEQ(FB4, kFB4, tauFB4))) * (1 - HillEQ(RTK1i, ki1, taui1))
    RTK2    = RTK2b + (RTK2t - RTK2b) * (1 - G23 * HillEQ(FB3, kFB3, tauFB3)) * (1 - G24 * HillEQ(FB4, kFB4, tauFB4))
    RTK3    = RTK3b + (RTK3t - RTK3b) * (1 - G33 * HillEQ(FB3, kFB3, tauFB3)) * (1 - G34 * HillEQ(FB4, kFB4, tauFB4))
    RAS     = (RASb + (RASt - RASb) * HillEQ(RTK1 + RTK2, k1, tau1)) * (1 - Gspry * HillEQ(FB2, kFB2, tauFB2))
    BRAF    = (BRAFb + (BRAFt - BRAFb) * HillEQ(RAS, k2, tau2)) * (1 - HillEQ(RAFi, ki2, taui2))
    CRAF    = CRAFb + (CRAFt - CRAFb) * HillEQ(RAS, k5, tau5)
    MEK     = (MEKb + (MEKt - MEKb) * HillEQ(BRAF + CRAF, k3, tau3)) * (1 - HillEQ(MEKi, ki3, taui3))
    ERK     = (ERKb + (ERKt - ERKb) * HillEQ(MEK, k4, tau4)) * (1 - Gdusp * HillEQ(FB1, kFB1, tauFB1)) * (1 - HillEQ(ERKi, ki4, taui4))
    PI3K    = PI3Kb + (PI3Kt - PI3Kb) * HillEQ(RTK3 + wRAS * RAS, k7, tau7)
    AKT     = (AKTb + (AKTt - AKTb) * HillEQ(PI3K, k8, tau8)) * (1 - HillEQ(AKTi, ki5, taui5))
    S6      = S6b + (S6t - S6b) * HillEQ(wOR * ERK + (1 - wOR) * AKT, k6, tau6)

    # rxns (22)
    fb1        = r1 * (ERK - FB1)
    fb2        = r2 * (ERK - FB2)
    fb3        = r3 * (ERK - FB3)
    TD         = r5 * (S6 - TD1)
    cell       = (umax * HillEQ(TD1, kg, taug) - dmax) * CELLS * (1 - CELLS / Vmax)
    fb4        = r4 * (AKT - FB4)
    PK1a_RAFi  = ka2 * F2 * RAFi_gut
    PK1a_MEKi  = ka3 * F3 * MEKi_gut
    PK1a_ERKi  = ka4 * F4 * ERKi_gut
    PK1a_AKTi  = ka5 * F5 * AKTi_gut
    PK2_RTK1i  = ke1 * RTK1i_blood
    PK2_RAFi   = ke2 * RAFi_blood
    PK2_MEKi   = ke3 * MEKi_blood
    PK2_ERKi   = ke4 * ERKi_blood
    PK2_AKTi   = ke5 * AKTi_blood
    PK3_MEKi   = q2 / V3 * MEKi_blood - q2 / V3b * MEKi_V3
    PK1a_RTK1i = ka1 * F1 * RTK1i_gut
    PK1b_RTK1i = ka1 * (1 - F1) * RTK1i_gut
    PK1b_RAFi  = ka2 * (1 - F2) * RAFi_gut
    PK1b_MEKi  = ka3 * (1 - F3) * MEKi_gut
    PK1b_ERKi  = ka4 * (1 - F4) * ERKi_gut
    PK1b_AKTi  = ka5 * (1 - F5) * AKTi_gut

    # ODEs (17)
    du.AKTi_blood  =   PK1a_AKTi - PK2_AKTi
    du.AKTi_gut    = - PK1a_AKTi - PK1b_AKTi
    du.CELLS       =   cell
    du.ERKi_blood  =   PK1a_ERKi - PK2_ERKi
    du.ERKi_gut    = - PK1a_ERKi - PK1b_ERKi
    du.FB1         =   fb1
    du.FB2         =   fb2
    du.FB3         =   fb3
    du.FB4         =   fb4
    du.MEKi_blood  =   PK1a_MEKi - PK2_MEKi - PK3_MEKi
    du.MEKi_gut    = - PK1a_MEKi - PK1b_MEKi
    du.MEKi_V3     =   PK3_MEKi
    du.RAFi_blood  =   PK1a_RAFi - PK2_RAFi
    du.RAFi_gut    = - PK1a_RAFi - PK1b_RAFi
    du.RTK1i_blood =   PK1a_RTK1i - PK2_RTK1i
    du.RTK1i_gut   = - PK1a_RTK1i - PK1b_RTK1i
    du.TD1         =   TD

end

# define function
function HillEQ(x, k, tau)
    a = max(x,0.0)
    a^k/(tau^k + a^k)
end


# params
p = ComponentArray(
  RASb   = 0    , #   param 0
  RASt   = 1    , #   param 1
  k1     = 1    , #   param 2
  tau1   = 1    , #   param 3
  k3     = 1    , #   param 4
  tau3   = 1    , #   param 5
  MEKt   = 1    , #   param 6
  MEKb   = 0    , #   param 7
  k2     = 1    , #   param 8
  tau2   = 1    , #   param 9
  ERKb   = 0    , #   param 10
  ERKt   = 1    , #   param 11
  k4     = 1    , #   param 12
  kFB1   = 1    , #   param 13
  tauFB1 = 1    , #   param 14
  tau4   = 1    , #   param 15
  S6b    = 0    , #   param 16
  S6t    = 1    , #   param 17
  k6     = 1    , #   param 18
  tau6   = 1    , #   param 19
  k5     = 1    , #   param 20
  tau5   = 1    , #   param 21
  Vmax   = 10   , #   param 22
  dmax   = 0    , #   param 23
  kg     = 1    , #   param 24
  taug   = 1    , #   param 25
  umax   = 1    , #   param 26
  wOR    = 0.8  , #   param 27
  AKTb   = 1    , #   param 28
  AKTt   = 1    , #   param 29
  k8     = 1    , #   param 30
  tau8   = 1    , #   param 31
  PI3Kb  = 1    , #   param 32
  PI3Kt  = 1    , #   param 33
  k7     = 1    , #   param 34
  tau7   = 1    , #   param 35
  ki1    = 1    , #   param 36
  taui1  = 1    , #   param 37
  ki2    = 1    , #   param 38
  taui2  = 1    , #   param 39
  kFB2   = 1    , #   param 40
  tauFB2 = 1    , #   param 41
  kFB3   = 1    , #   param 42
  ki4    = 1    , #   param 43
  tauFB3 = 1    , #   param 44
  taui4  = 1    , #   param 45
  BRAFb  = 1    , #   param 46
  BRAFt  = 1    , #   param 47
  CRAFb  = 1    , #   param 48
  CRAFt  = 1    , #   param 49
  ki3    = 1    , #   param 50
  taui3  = 1    , #   param 51
  G13    = 1    , #   param 52
  G23    = 1    , #   param 53
  RTK2b  = 1    , #   param 54
  RTK2t  = 1    , #   param 55
  ki5    = 1    , #   param 56
  taui5  = 1    , #   param 57
  G14    = 1    , #   param 58
  RTK1b  = 1    , #   param 59
  RTK1t  = 1    , #   param 60
  kFB4   = 1    , #   param 61
  tauFB4 = 1    , #   param 62
  G24    = 1    , #   param 63
  F1     = 1    , #   param 64
  V1     = 1    , #   param 65
  ka1    = 1    , #   param 66
  ke1    = 1    , #   param 67
  p1     = 1    , #   param 68
  G33    = 1    , #   param 69
  G34    = 1    , #   param 70
  RTK3b  = 1    , #   param 71
  F2     = 1    , #   param 72
  V2     = 1    , #   param 73
  ka2    = 1    , #   param 74
  ke2    = 1    , #   param 75
  F3     = 1    , #   param 76
  V3     = 1    , #   param 77
  ka3    = 1    , #   param 78
  ke3    = 1    , #   param 79
  p2     = 1    , #   param 80
  p3     = 1    , #   param 81
  F4     = 1    , #   param 82
  V4     = 1    , #   param 83
  ka4    = 1    , #   param 84
  ke4    = 1    , #   param 85
  p4     = 1    , #   param 86
  wRAS   = 1    , #   param 87
  RTK3t  = 1    , #   param 88
  F5     = 1    , #   param 89
  V5     = 1    , #   param 90
  ka5    = 1    , #   param 91
  ke5    = 1    , #   param 92
  p5     = 1    , #   param 93
  r4     = 1    , #   param 94
  r2     = 1    , #   param 95
  r3     = 1    , #   param 96
  r1     = 1    , #   param 97
  q2     = 1    , #   param 98
  V3b    = 1    , #   param 99
  r5     = 1    , #   param 100
  Gdusp  = 1    , #   param 101
  Gspry  = 1    #   param 102
)

# ICs
u0 = ComponentArray(
    TD1         = 0  , #   species 6
    CELLS       = 1  , #   species 7
    FB1         = 0  , #   species 8; DUSP
    FB2         = 0  , #   species 9; SPRY
    FB3         = 0  , #   species 10; MYC
    FB4         = 0  , #   species 20; FOXO
    RTK1i_blood = 0  , #   species 22
    RAFi_gut    = 0  , #   species 23
    RAFi_blood  = 0  , #   species 24
    MEKi_gut    = 0  , #   species 25
    MEKi_blood  = 0  , #   species 26
    ERKi_gut    = 0  , #   species 27
    ERKi_blood  = 0  , #   species 28
    AKTi_gut    = 0  , #   species 29
    AKTi_blood  = 0  , #   species 30
    MEKi_V3     = 0  , #   species 31
    RTK1i_gut   = 0  #   species 32
)