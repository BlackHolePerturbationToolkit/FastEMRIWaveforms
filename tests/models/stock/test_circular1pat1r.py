"""Tests of the 1PAT1R model (arXiv:2510.16113): the trajectory model
`few.trajectory.models.Circular1PAT1R`, the amplitude model
`few.amplitude.models.Circular1PAT1RInterpAmplitude` and the waveform model
`few.waveform.GSFCircular1PAT1RWaveform`.

The model was ported from FEW v2 (upstream FastEMRIWaveforms pull request 203). The reference
values below were generated with that implementation (commit b1559b72), and the tests check that
this one reproduces them. Two conventions differ:

- FEW v2 integrates in the rescaled time ``nu t / M``, with ``nu Phi_phi`` as the phase; here the
  time is ``t / M`` and the phase is ``Phi_phi``, so the reference derivatives are multiplied
  by ``nu``.
- FEW v3 adopts a new polarisation convention under which the amplitudes, and so the waveform,
  carry the opposite overall sign.
"""

import pickle

import numpy as np
import pytest

from few.constants import YRSID_SI
from few.utils.analysis import get_mismatch

# fmt: off
UPSTREAM_CASES = {
    'emri': dict(
        m1=1000000.0, m2=10.0, chi1=1e-05, chi2=0.1, p0=10.0, T=0.1,
        p_flux_cancel=6.000001239126658, min_p=6.000001239126658,
        # (p, deltaM, delta_chit1, pdot, deltaMdot, delta_chit1dot), derivatives w.r.t. nu t / M
        rhs=[
            (6.020001239126658, 0.0, 0.0, -7.122959902839892, 2.9509070374605606e-06, 4.3585467965418987e-10),
            (12.042613993114934, 0.00025, 0.0005, -0.0089720560957865, 2.0057909249809437e-09, 8.382202050075232e-13),
            (18.06522674710321, 0.0005, 0.001, -0.002314146263631774, 4.187525892803489e-11, 3.2152440640771225e-14),
            (24.087839501091487, 0.00075, 0.0015, -0.0009377684780694591, 2.874478390025622e-12, 3.398185914068005e-15),
            (29.99, 0.000995, 0.00199, -0.0004780919308996485, 3.8148459844616423e-13, 6.265172338620158e-16),
        ],
        # end of the trajectory: (t [s], p, Phi_phi, deltaM, delta_chit1)
        end=(3155814.97635456, 9.88182666525758, 20440.761456065888, 8.563578293581497e-08, 2.683747088567919e-11),
        end_no_evolve=(3155814.97635456, 9.881826665256545, 20440.76145606692, 0.0, 0.0),
    ),
    'emri_long': dict(
        m1=1000000.0, m2=10.0, chi1=0.0002, chi2=-0.5, p0=12.0, T=4.0,
        p_flux_cancel=6.000001239233336, min_p=6.000001239233336,
        # (p, deltaM, delta_chit1, pdot, deltaMdot, delta_chit1dot), derivatives w.r.t. nu t / M
        rhs=[
            (6.020001239233336, 0.0, 0.0, -6.929182312530062, 2.950907036844779e-06, 4.35854679574823e-10),
            (12.04261399319481, 0.00025, 0.0005, -0.008971356696393325, 2.0057909248512877e-09, 8.382202049616794e-13),
            (18.06522674715628, 0.0005, 0.001, -0.0023140701771275267, 4.1875258926880644e-11, 3.2152440640026666e-14),
            (24.087839501117756, 0.00075, 0.0015, -0.000937750446637917, 2.874478389996627e-12, 3.3981859140392858e-15),
            (29.99, 0.000995, 0.00199, -0.0004780856794982202, 3.8148459844616423e-13, 6.265172338620158e-16),
        ],
        # end of the trajectory: (t [s], p, Phi_phi, deltaM, delta_chit1)
        end=(124537432.33174516, 6.010001239229108, 794640.3003127389, 1.1033686941934748e-05, 2.3975048229180405e-09),
        end_no_evolve=(124537432.26943728, 6.010001239229028, 794640.2996987858, 0.0, 0.0),
    ),
    'imri': dict(
        m1=1000000.0, m2=10000.0, chi1=0.01, chi2=0.1, p0=20.0, T=1.0,
        p_flux_cancel=6.001230561374895, min_p=6.001230561374895,
        # (p, deltaM, delta_chit1, pdot, deltaMdot, delta_chit1dot), derivatives w.r.t. nu t / M
        rhs=[
            (6.021230561374894, 0.0, 0.0, -1.3215747610343878, 2.9438205780572065e-06, 4.2637965626845153e-07),
            (12.043534440426427, 0.00025, 0.0005, -0.008888717830407443, 2.0042974499629396e-09, 8.212026926700985e-10),
            (18.06583831947796, 0.0005, 0.001, -0.002304733155525217, 4.1861960035372297e-11, 3.1511130911736736e-11),
            (24.088142198529496, 0.00075, 0.0015, -0.0009354286970340192, 2.8741442951685844e-12, 3.33097044836752e-12),
            (29.99, 0.000995, 0.00199, -0.0004772477069346689, 3.8148459844616423e-13, 6.141846527490879e-13),
        ],
        # end of the trajectory: (t [s], p, Phi_phi, deltaM, delta_chit1)
        end=(1405040.3590668836, 6.011230561395888, 4596.4871638925715, 1.258210411184072e-05, 2.7896908190276984e-06),
        end_no_evolve=(1405040.2501481064, 6.011230561403715, 4596.486259690234, 0.0, 0.0),
    ),
    'imri_plunge': dict(
        m1=100000.0, m2=1000.0, chi1=-0.05, chi2=0.7, p0=15.0, T=5.0,
        p_flux_cancel=6.001198655631914, min_p=6.1623509159826755,
        # (p, deltaM, delta_chit1, pdot, deltaMdot, delta_chit1dot), derivatives w.r.t. nu t / M
        rhs=[
            (6.021198655631913, 0.0, 0.0, 1.9695884814582993, 2.9440042571820246e-06, 4.2640287094079795e-07),
            (12.043510551201784, 0.00025, 0.0005, -0.009100091025188764, 2.0043361958141122e-09, 8.212161242390386e-10),
            (18.065822446771655, 0.0005, 0.001, -0.002327595304489109, 4.1862305134454335e-11, 3.151134915227108e-11),
            (24.088134342341526, 0.00075, 0.0015, -0.0009408336613291557, 2.8741529656969985e-12, 3.330978867453165e-12),
            (29.99, 0.000995, 0.00199, -0.0004791189960826715, 3.8148459844616423e-13, 6.141846527490879e-13),
        ],
        # end of the trajectory: (t [s], p, Phi_phi, deltaM, delta_chit1)
        end=(37826.86223605223, 6.1723509159827, 1798.4026866902855, 1.0094687061838284e-05, 2.29089535065241e-06),
        end_no_evolve=(37826.85453211982, 6.172350915982761, 1798.402015779095, 0.0, 0.0),
    ),
    'comparable': dict(
        m1=100000.0, m2=25000.0, chi1=0.3, chi2=-0.3, p0=25.0, T=5.0,
        p_flux_cancel=6.025814083176497, min_p=6.025814083176497,
        # (p, deltaM, delta_chit1, pdot, deltaMdot, delta_chit1dot), derivatives w.r.t. nu t / M
        rhs=[
            (6.045814083176497, 0.0, 0.0, -0.03259306150521839, 2.806053959562465e-06, 6.6741841097224135e-06),
            (12.061941197956271, 0.00025, 0.0005, -0.007599665950697318, 1.9746905883959304e-09, 1.3235637050296306e-08),
            (18.078068312736043, 0.0005, 0.001, -0.0021513188838780005, 4.159699854429353e-11, 5.115758239173001e-10),
            (24.09419542751582, 0.00075, 0.0015, -0.0008970340606522725, 2.867472252100242e-12, 5.4261007025760635e-11),
            (29.99, 0.000995, 0.00199, -0.0004634222175558409, 3.8148459844616423e-13, 1.0024476228309515e-11),
        ],
        # end of the trajectory: (t [s], p, Phi_phi, deltaM, delta_chit1)
        end=(29440.638717961985, 6.0358140831766836, 589.118860584478, 3.730470203765166e-05, 0.00011444551989707139),
        end_no_evolve=(29440.611565868316, 6.035814083176498, 589.1168505236084, 0.0, 0.0),
    ),
    'equal': dict(
        m1=50000.0, m2=50000.0, chi1=0.1, chi2=0.2, p0=18.0, T=5.0,
        p_flux_cancel=6.040928568741925, min_p=6.040928568741925,
        # (p, deltaM, delta_chit1, pdot, deltaMdot, delta_chit1dot), derivatives w.r.t. nu t / M
        rhs=[
            (6.060928568741924, 0.0, 0.0, -0.02286769882946955, 2.7249610882839225e-06, 1.0165039303520845e-05),
            (12.07325807408315, 0.00025, 0.0005, -0.00755490659782206, 1.956730142607068e-09, 2.0521432334998613e-08),
            (18.085587579424374, 0.0005, 0.001, -0.002141422107325689, 4.1435021538360604e-11, 7.967214544122664e-10),
            (24.097917084765598, 0.00075, 0.0015, -0.0008935364363202983, 2.8633786872281887e-12, 8.46814050624773e-11),
            (29.99, 0.000995, 0.00199, -0.00046189780162977435, 3.8148459844616423e-13, 1.5663244106733615e-11),
        ],
        # end of the trajectory: (t [s], p, Phi_phi, deltaM, delta_chit1)
        end=(3916.982594031634, 6.050928568742237, 155.75796267884658, 4.00358324236722e-05, 0.00018882823132765724),
        end_no_evolve=(3916.9613560805847, 6.050928568741939, 155.7558463907339, 0.0, 0.0),
    ),
}

UPSTREAM_AMPLITUDE_P = [6.5, 14.166666666666666, 21.833333333333332, 29.5]
UPSTREAM_AMPLITUDE_DELTAM = [0.0, 0.0006666666666666666, 0.0013333333333333333, 0.002]
UPSTREAM_AMPLITUDE_DELTA_CHIT1 = [0.0, 0.0003333333333333333, 0.0006666666666666666, 0.001]
UPSTREAM_AMPLITUDE_MODES = [(2, 2, 0, 0), (2, 1, 0, 0), (3, 3, 0, 0), (4, 2, 0, 0), (5, 5, 0, 0)]
UPSTREAM_AMPLITUDE_PIECES = {
    '0PA': [
        [(0.8629363759020275-0.2907486604093471j), (-0.04104084480138253-0.13720706614409442j), (0.14681343095517896+0.21353319062467163j), (0.003405967856371009-0.0023800735315943457j), (-0.031962562270203096-0.018023229295927354j)],
        [(0.40500521886671575-0.08234927667869277j), (-0.005497336655817863-0.03991508856337027j), (0.026568167181490993+0.07639794160386698j), (0.000907182758551373-0.0002628319538655713j), (-0.0029090537988640513-0.004503685864157672j)],
        [(0.2702765004361962-0.03574015158391681j), (-0.0017542573025869563-0.020700499315706836j), (0.009274663424783534+0.04253216623377724j), (0.00041049810034871493-7.187874337838647e-05j), (-0.0006849895826331486-0.0017874315405996136j)],
        [(0.20317725110461224-0.019416419667643393j), (-0.0007839902281529472-0.013152549887176646j), (0.004334730164534882+0.027923006918619493j), (0.0002327370383433716-2.8481159886345355e-05j), (-0.00024139481342208056-0.0009007639100314914j)],
    ],
    '1PA': [
        [(-0.4434454525090715-1.1667913407460573j), (-0.04014679254441139+0.3161557558780705j), (0.10479688073968232-0.6951269101473558j), (-0.016696592338744612-0.0016983271208626102j), (0.08082375003998934+0.13992717263972068j)],
        [(0.016332969652943508-0.07705996083388003j), (0.007332893199482072+0.07945971031240301j), (-0.030451324556483795-0.15097543072848463j), (-0.002758939890163838+0.0006953778682323663j), (0.009741179545546954+0.017717734055190545j)],
        [(0.011540122686531734-0.02560155995023427j), (0.0025598778784041553+0.04102210624406984j), (-0.012271436652396175-0.0827978259091166j), (-0.0012345523588942191+0.00019577503863757732j), (0.0023837165042017963+0.006938231386781375j)],
        [(0.00737277038485909-0.011991781743625772j), (0.0011907396883603094+0.026080145606754902j), (-0.006111611889032326-0.054449777724336346j), (-0.0006982958306960825+7.848366560090455e-05j), (0.0008577114082471508+0.0035062412311576384j)],
    ],
    '1PAchi1': [
        [(-0.14418734702636057+0.03864420022976022j), (0.029704649683706445+0.10025799905174074j), (-0.027863185563173822-0.04982583518173001j), (-0.0007190278017551464+0.0005853440994261592j), (0.010245892836817854+0.007425618810454932j)],
        [(-0.01385777414536072+0.0025710462268561047j), (0.002362660645689471+0.017207028985415086j), (-0.0011808929892786208-0.003779150823963268j), (-5.0811790391812166e-05+1.591086222782574e-05j), (0.00021734819224289087+0.0003672518605409388j)],
        [(-0.00432385723471927+0.0005323096758792367j), (0.0005898058660220954+0.006971507017213215j), (-0.0001987852093463879-0.0009947638391025974j), (-1.1525763172341787e-05+2.1481844445605435e-06j), (2.4720805873250256e-05+6.889218715277919e-05j)],
        [(-0.0019634726660341844+0.0001762045086082105j), (0.00022385802628713903+0.003759781543810536j), (-5.697410637355253e-05-0.0003968965706301216j), (-4.081024503108647e-06+5.278683970097004e-07j), (5.348206989080157e-06+2.113727614935719e-05j)],
    ],
    '1PAchi2': [
        [(-0.048299351048377216+0.016281215884057485j), (-0.011824461274691533-0.039541015074126766j), (-0.01522902077832976-0.022149789156818988j), (0.00036762740500127685-0.0002568962201059208j), (0.006810611803089445+0.0038404060644699825j)],
        [(-0.006001933958112215+0.0012203695810613256j), (-0.0016931456662164074-0.01229362211672633j), (-0.0008050856352495061-0.00231505940176202j), (3.767334595749015e-05-1.0914844923297696e-05j), (0.0001889316550322908+0.00029249676454698095j)],
        [(-0.001978720508705914+0.0002616571689909011j), (-0.00048076180751554804-0.005673062306774202j), (-0.00014331810096875733-0.0006572345556022221j), (9.228346063198912e-06-1.6158952207577693e-06j), (2.297212490874196e-05+5.994412419914128e-05j)],
        [(-0.0009206443694315815+8.79804109813416e-05j), (-0.0001931519078369871-0.003240397757092746j), (-4.212134033017649e-05-0.0002713328010765572j), (3.3782091646408244e-06-4.134078358671057e-07j), (5.121766793686345e-06+1.911185504753833e-05j)],
    ],
    '1PAdeltam': [
        [(-0.22149041073578324+0.05395019679050658j), (-0.028985287643405-0.01852039848260703j), (0.04689609662015437-0.00426049003806564j), (0.0002793084519591353-0.001945690742122484j), (-0.030724726657554158-0.0037323672239934734j)],
        [(-0.154121640284537-0.019574329459944792j), (-0.0040977702287349005-0.0007570361613545712j), (0.015329525004822604-0.008999964481710476j), (0.00017729012779659902-0.0002528629226775101j), (-0.0034056633911872898-0.001563874852190993j)],
        [(-0.10043670532257157-0.011739808025887047j), (-0.0013593700404026412-0.000141559666627971j), (0.006140734045512531-0.0033347180476990534j), (0.00010057837996284909-7.412635573286182e-05j), (-0.0008774216256781502-0.0008713669851661983j)],
        [(-0.0740029975235088-0.007238993628149896j), (-0.0006217039977763165-3.829599458347356e-05j), (0.0030605617717977835-0.001627835720193909j), (6.23220435797379e-05-3.04410805929796e-05j), (-0.00032285162249152553-0.0004903338040502793j)],
    ],
}
UPSTREAM_AMPLITUDE_FULL = [
    [(0.7482866469840139-0.5175179737224862j), (-0.02581805007464822-0.045939114756948785j), (0.09934101454171254+0.06777683546270846j), (-0.00013008251919555523-0.0025642695173881845j), (-0.01212467637548927+0.0017621544496314839j)],
    [(0.4059019276137883-0.09733981452510494j), (-0.0024728097613663383-0.015602862329149281j), (0.013836554693405815+0.03407549951925225j), (0.00034020609216737347-0.00011912411365871197j), (-0.0009384895498311582-0.0012138778380547859j)],
    [(0.271834989493434-0.04077661255145932j), (-0.0007883329049223504-0.008332072528684358j), (0.004697727768760958+0.01915891298701441j), (0.0001600844686068992-3.2097089314205664e-05j), (-0.00021449835646721044-0.0004948938627625431j)],
    [(0.2042957897975673-0.021788971450254834j), (-0.00035308108101475425-0.0053752237268672j), (0.00216440462342771+0.012586846685029495j), (9.183931725585962e-05-1.2635779335650318e-05j), (-7.421039976576381e-05-0.00024933081703363213j)],
]
UPSTREAM_AMPLITUDE_ZERO_PA = [
    [(0.8629363759020275-0.2907486604093471j), (-0.02569563327237485-0.08590521152962141j), (0.09191974725521056+0.13369292431297222j), (0.003405967856371009-0.0023800735315943457j), (-0.02001172935194835-0.011284326446332585j)],
    [(0.40500521886671575-0.08234927667869277j), (-0.003441877168130829-0.024990798379573693j), (0.016634303799509996+0.04783267741484564j), (0.000907182758551373-0.0002628319538655713j), (-0.001821355772449925-0.0028197533676372023j)],
    [(0.2702765004361962-0.03574015158391681j), (-0.0010983388020107583-0.01296056261867034j), (0.0058068578081491564+0.026629348180133187j), (0.00041049810034871493-7.187874337838647e-05j), (-0.00042887131578114027-0.001119109160374215j)],
    [(0.20317725110461224-0.019416419667643393j), (-0.0004908555242767566-0.008234798775051566j), (0.0027139703673652762+0.017482567649744433j), (0.0002327370383433716-2.8481159886345355e-05j), (-0.00015113705942374219-0.0005639674136624973j)],
]
UPSTREAM_WAVEFORM_SAMPLES = [0, 1000, 5000, 12345, 20000, 31000]
UPSTREAM_WAVEFORM = {
    'emri': [(0.2658415715805257-0.0985372263777259j), (-0.2569800397002255-0.07340741310563423j), (0.01602104311589445-0.262181908355758j), (-0.21231492367714713-0.15839068467421494j), (0.24561428856010534+0.1516375025644491j), (0.2125515988915843-0.1755586386676961j)],
    'imri': [(0.14637312253107843-0.021562254718392876j), (0.11297804543732465-0.10579080724186024j), (0.1486735588785769-0.01589283730650984j), (-0.021893316157990197+0.15871407278336355j), (0.054405624964503956+0.1328765881594996j), (0.0992917432938365-0.13070119253794016j)],
}
# fmt: on

CASE_NAMES = list(UPSTREAM_CASES)

# base parameters of the waveform tests ported from FEW v2
PARAMS = dict(
    m1=1e6,
    m2=1e1,
    chi1=1e-5,
    chi2=0.1,
    p=10.0,
    Phi_phi=1.0,
    distance=1.0,
    theta=0.7,
    phi=-np.pi / 2,
)
DT = 10.0


def _to_host(arr):
    """Bring a backend array (NumPy or CuPy) to the host as a NumPy array."""
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)


def _nu(case):
    return case["m1"] * case["m2"] / (case["m1"] + case["m2"]) ** 2


def _trajectory_parameters(case, **overrides):
    parameters = dict(
        m1=case["m1"],
        m2=case["m2"],
        chi1=case["chi1"],
        chi2=case["chi2"],
        p=case["p0"],
        Phi_phi=0.0,
    )
    parameters.update(overrides)
    return parameters


def _model(case, **kwargs):
    from few.trajectory.models import Circular1PAT1R

    model = Circular1PAT1R(**kwargs)
    model.set_parameters(_trajectory_parameters(case))
    return model


def _polarisations(model, parameters, duration, output_domain="td"):
    generator = model(
        dict(parameters),
        output_domain=output_domain,
        output_frame="source",
        trajectory_kwargs=dict(duration=duration),
    )
    return _to_host(generator.get_polarisations(dt=DT, output_frame="source"))


@pytest.fixture(scope="module")
def amplitude():
    from few.amplitude.models import Circular1PAT1RInterpAmplitude

    return Circular1PAT1RInterpAmplitude()


@pytest.fixture(scope="module")
def waveform():
    from few.waveform import GSFCircular1PAT1RWaveform

    return GSFCircular1PAT1RWaveform()


# -- parameters -------------------------------------------------------------------------------


def test_reduced_spins_round_trip():
    from few.parameters.mappings.common import chi_to_chit, chit_to_chi

    chi1, chi2, nu = 0.3, -0.7, 0.16
    chit1, chit2 = chi_to_chit(chi1, chi2, nu)
    # chit_i = chi_i m_i / (m1 + m2), with m1 >= m2
    m1 = 0.5 * (1 + np.sqrt(1 - 4 * nu))
    assert chit1 == pytest.approx(chi1 * m1, rel=1e-15)
    assert chit2 == pytest.approx(chi2 * (1 - m1), rel=1e-15)
    assert chit_to_chi(chit1, chit2, nu) == pytest.approx((chi1, chi2), rel=1e-14)


def test_model_is_registered_under_its_new_and_its_few_v2_names():
    from few.amplitude.models import (
        STOCK_AMPLITUDE_OPTIONS,
        Circular1PAT1RInterpAmplitude,
    )
    from few.parameters.models import (
        STOCK_MODEL_PARAMETERS,
        Circular1PAT1RModelParameters,
    )
    from few.trajectory.models import STOCK_TRAJECTORY_OPTIONS, Circular1PAT1R

    assert STOCK_TRAJECTORY_OPTIONS["Circular1PAT1R"] is Circular1PAT1R
    assert (
        STOCK_AMPLITUDE_OPTIONS["Circular1PAT1RInterpAmplitude"]
        is Circular1PAT1RInterpAmplitude
    )
    assert STOCK_MODEL_PARAMETERS["Circular1PAT1R"] is Circular1PAT1RModelParameters
    with pytest.warns(DeprecationWarning):
        assert STOCK_TRAJECTORY_OPTIONS["TrajectoryCirc1PAT1R"] is Circular1PAT1R
    with pytest.warns(DeprecationWarning):
        assert (
            STOCK_AMPLITUDE_OPTIONS["AmplitudeCirc1PAT1R"]
            is Circular1PAT1RInterpAmplitude
        )


def test_model_cites_the_1pat1r_paper(amplitude):
    from few.core.citations import REFERENCE
    from few.trajectory.models import Circular1PAT1R

    assert REFERENCE.CIRC_1PAT1R in Circular1PAT1R.module_references()
    assert REFERENCE.CIRC_1PAT1R in amplitude.module_references()


# -- trajectory model -------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASE_NAMES)
def test_flux_cancellation_radius_matches_few_v2(name):
    case = UPSTREAM_CASES[name]
    model = _model(case)
    assert model.p_flux_cancel == pytest.approx(case["p_flux_cancel"], abs=1e-12)
    domain = model.model_parameters.domain
    assert domain.p_flux_cancel == model.p_flux_cancel
    assert domain.min_p(
        chi1=model.parameters["chi1"], apply_edge_buffer=False
    ) == pytest.approx(case["min_p"], abs=1e-12)
    # trajectories stop a buffer above it
    assert model.get_min_p(0.0, 1.0) == pytest.approx(case["min_p"] + 0.01, abs=1e-12)
    assert model.get_state_element_bounds(np.array([10.0, 0.0, 0.0, 0.0]), "p")[
        0
    ] == model.get_min_p(0.0, 1.0)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_rhs_matches_few_v2(name):
    """The derivatives agree with those of FEW v2 to rounding error, on both the Python path and
    the jitted kernel."""
    from few.trajectory.models.kernels import RHS_KERNEL_SUCCESS

    case = UPSTREAM_CASES[name]
    nu = _nu(case)
    model = _model(case)
    kernel = model.get_rhs_kernel()
    assert kernel is not None
    kernel_args = model.get_rhs_kernel_args()

    for p, deltaM, delta_chit1, pdot, deltaMdot, delta_chit1dot in case["rhs"]:
        y = np.array([p, 0.0, deltaM, delta_chit1])
        ydot = np.zeros(4)
        model.evaluate_rhs(ydot, y)
        expected = [nu * pdot, p**-1.5, nu * deltaMdot, nu * delta_chit1dot]
        np.testing.assert_allclose(ydot, expected, rtol=1e-13, atol=0.0)

        ydot_kernel = np.zeros(4)
        assert kernel(0.0, y, ydot_kernel, kernel_args) == RHS_KERNEL_SUCCESS
        np.testing.assert_array_equal(ydot_kernel, ydot)


def test_primary_is_not_evolved_when_switched_off():
    case = UPSTREAM_CASES["imri"]
    model = _model(case, evolve_primary=False)
    y = np.array([8.0, 0.0, 1e-4, 2e-4])
    ydot = np.zeros(4)
    model.evaluate_rhs(ydot, y)
    assert ydot[0] < 0 and ydot[1] == 8.0**-1.5
    assert np.all(ydot[2:] == 0.0)

    ydot_kernel = np.ones(4)
    model.get_rhs_kernel()(0.0, y, ydot_kernel, model.get_rhs_kernel_args())
    np.testing.assert_array_equal(ydot_kernel, ydot)


@pytest.mark.parametrize("use_rhs_kernel", [False, True])
@pytest.mark.parametrize("evolve_primary", [True, False])
@pytest.mark.parametrize("name", CASE_NAMES)
def test_trajectory_matches_few_v2(name, evolve_primary, use_rhs_kernel):
    """Trajectories through `EvolveTrajectory` end where those of FEW v2 do: the final time
    agrees to better than a millisecond and the final phase to better than a microradian (over
    up to 8e5 radians)."""
    from few.trajectory import EvolveTrajectory
    from few.trajectory.models import Circular1PAT1R

    case = UPSTREAM_CASES[name]
    t_end, p_end, Phi_end, deltaM_end, delta_chit1_end = case[
        "end" if evolve_primary else "end_no_evolve"
    ]

    trajectory = EvolveTrajectory(
        model=Circular1PAT1R,
        evolve_primary=evolve_primary,
        use_rhs_kernel=use_rhs_kernel,
    )
    result = trajectory(
        _trajectory_parameters(case), duration=case["T"] * YRSID_SI, abs_tol=1e-13
    )

    assert result.get("t")[-1] == pytest.approx(t_end, abs=1e-3)
    assert result.get("p")[-1] == pytest.approx(p_end, abs=1e-9)
    assert result.get("Phi_phi")[-1] == pytest.approx(Phi_end, abs=1e-6)
    assert result.get("deltaM")[-1] == pytest.approx(deltaM_end, abs=1e-12)
    assert result.get("delta_chit1")[-1] == pytest.approx(delta_chit1_end, abs=1e-12)
    assert np.all(np.diff(result.get("p")) < 0)


def test_plunging_trajectory_stops_above_the_flux_cancellation_radius():
    from few.trajectory import EvolveTrajectory
    from few.trajectory.models import Circular1PAT1R

    case = UPSTREAM_CASES["comparable"]
    trajectory = EvolveTrajectory(model=Circular1PAT1R)
    result = trajectory(_trajectory_parameters(case), duration=case["T"] * YRSID_SI)
    # this binary's flux cancels at p ~ 6.026, above the inner edge of the data
    assert case["p_flux_cancel"] > 6.02
    assert result.get("p")[-1] == pytest.approx(case["p_flux_cancel"] + 0.01, abs=1e-8)
    assert result.get("t")[-1] < case["T"] * YRSID_SI


def test_trajectory_can_be_integrated_backwards():
    from few.trajectory import EvolveTrajectory
    from few.trajectory.models import Circular1PAT1R

    case = UPSTREAM_CASES["imri"]
    trajectory = EvolveTrajectory(model=Circular1PAT1R)
    result = trajectory(
        _trajectory_parameters(case, p=10.0),
        duration=1e5,
        integration_direction="backwards",
    )
    p = result.get("p")
    assert p[0] == 10.0 and p[-1] > 10.0
    # the primary absorbs energy, so its mass was smaller in the past
    assert result.get("deltaM")[-1] < 0


@pytest.mark.parametrize("p0", [5.9, 6.005, 30.5])
def test_initial_p_outside_the_data_is_rejected(p0):
    from few.trajectory import EvolveTrajectory
    from few.trajectory.models import Circular1PAT1R

    trajectory = EvolveTrajectory(model=Circular1PAT1R)
    with pytest.raises(ValueError, match="'p'"):
        trajectory(_trajectory_parameters(UPSTREAM_CASES["emri"], p=p0), duration=1e4)


def test_initial_p_below_the_flux_cancellation_radius_is_rejected():
    from few.trajectory import EvolveTrajectory
    from few.trajectory.models import Circular1PAT1R

    case = UPSTREAM_CASES["comparable"]
    # inside the data and outside the ISCO, but where the 1PA flux has cancelled the 0PA flux
    p0 = case["p_flux_cancel"] + 0.005
    trajectory = EvolveTrajectory(model=Circular1PAT1R)
    with pytest.raises(ValueError, match="'p'.*outside the domain"):
        trajectory(_trajectory_parameters(case, p=p0), duration=1e4)


def test_a_model_without_a_domain_is_rejected():
    from few.trajectory.models import Circular1PAT1R

    with pytest.raises(ValueError, match="bounded=True"):
        Circular1PAT1R(bounded=False)


def test_parameters_the_model_does_not_support_are_rejected():
    from few.trajectory import EvolveTrajectory
    from few.trajectory.models import Circular1PAT1R

    trajectory = EvolveTrajectory(model=Circular1PAT1R)
    parameters = _trajectory_parameters(UPSTREAM_CASES["emri"])
    with pytest.raises(ValueError, match="implicitly assumes e"):
        trajectory(dict(parameters, e=0.1), duration=1e4)
    del parameters["chi2"]
    with pytest.raises(ValueError, match="chi2"):
        trajectory(parameters, duration=1e4)


def test_downsampled_data_change_the_trajectory_slightly():
    """Downsampling the flux data (for convergence tests) is accepted per dataset, and moves the
    derivative by the interpolation error only."""
    from few.trajectory.models import Circular1PAT1R
    from few.trajectory.models.circular1pat1r import INTERPOLATION_KEYS

    case = UPSTREAM_CASES["imri"]
    y = np.array([9.0, 0.0, 0.0, 0.0])
    full, coarse = np.zeros(4), np.zeros(4)
    _model(case).evaluate_rhs(full, y)
    _model(case, downsample={key: 2 for key in INTERPOLATION_KEYS}).evaluate_rhs(
        coarse, y
    )
    assert coarse[0] != full[0]
    assert coarse[0] == pytest.approx(full[0], rel=1e-6)

    with pytest.raises(ValueError, match="Downsample keys"):
        Circular1PAT1R(downsample={"not a dataset": 2})
    with pytest.raises(ValueError, match="positive integers"):
        Circular1PAT1R(downsample={INTERPOLATION_KEYS[0]: 1.5})


def test_fallback_is_rejected():
    from few.trajectory.models import Circular1PAT1R, PN5Fallback

    with pytest.raises(ValueError, match="no out-of-grid fallback"):
        Circular1PAT1R(fallback=PN5Fallback)


def test_recommended_bounds():
    from few.trajectory.models import Circular1PAT1R

    model = Circular1PAT1R()
    nu = 0.01
    assert model.recommended_bounds_p0_from_nu(nu) == pytest.approx(
        (6.0 + 1.5 * nu**0.25, 2.2 * (0.1 / nu) ** 2)
    )
    assert model.recommended_bounds_chi1_from_nu(nu) == pytest.approx((-0.25, 0.25))
    with pytest.raises(ValueError):
        model.recommended_bounds_p0_from_nu(0.3)
    with pytest.warns(DeprecationWarning, match="recommended_bounds_chi1_from_nu"):
        assert model.recommended_bounds_a0_from_nu(nu) == pytest.approx((-0.25, 0.25))


def test_range_of_p_is_that_of_the_data():
    import h5py

    from few import get_file_manager
    from few.trajectory.models import Circular1PAT1R
    from few.trajectory.models.circular1pat1r import INTERPOLATION_KEYS

    model = Circular1PAT1R()
    with h5py.File(
        get_file_manager().get_file(model.flux_interpolant.filename)
    ) as data:
        grids = [
            data[key.rsplit("/", 1)[0] + "/Grid"][()] for key in INTERPOLATION_KEYS
        ]
    p_min = max(1.0 / grid[-1] for grid in grids)
    p_max = min(1.0 / grid[0] for grid in grids if grid[0] > 0)
    domain = model.model_parameters.domain
    assert (domain.p_min, domain.p_max) == (p_min, p_max)


def test_trajectory_pickles():
    from few.trajectory import EvolveTrajectory
    from few.trajectory.models import Circular1PAT1R

    trajectory = EvolveTrajectory(model=Circular1PAT1R, evolve_primary=False)
    restored = pickle.loads(pickle.dumps(trajectory))
    assert restored.model.evolve_primary is False
    parameters = _trajectory_parameters(UPSTREAM_CASES["emri"])
    expected = trajectory(dict(parameters), duration=1e5)
    result = restored(dict(parameters), duration=1e5)
    np.testing.assert_array_equal(result.get("p"), expected.get("p"))


# -- amplitude model --------------------------------------------------------------------------


def test_amplitude_modes(amplitude):
    library = amplitude.mode_library
    modes = _to_host(library.mode_arr_no_mask)
    # (l, m, 0, 0) for 2 <= l <= 5 and 0 <= m <= l
    assert modes.shape == (18, 4)
    assert modes[:, 0].min() == 2 and modes[:, 0].max() == 5
    assert np.all(modes[:, 2:] == 0)


@pytest.mark.parametrize("piece", list(UPSTREAM_AMPLITUDE_PIECES))
def test_amplitude_pieces_match_few_v2(amplitude, piece):
    """Each term of the post-adiabatic expansion is minus that of FEW v2 (the change of
    polarisation convention), to rounding error."""
    values = amplitude.get_amplitudes_single_piece(
        np.array(UPSTREAM_AMPLITUDE_P),
        data_key=piece,
        specific_modes=UPSTREAM_AMPLITUDE_MODES,
    )
    expected = -np.array(UPSTREAM_AMPLITUDE_PIECES[piece])
    np.testing.assert_allclose(_to_host(values), expected, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("zero_PA_amps_only", [False, True])
def test_amplitudes_match_few_v2(zero_PA_amps_only):
    from few.amplitude.models import Circular1PAT1RInterpAmplitude

    amplitude = Circular1PAT1RInterpAmplitude(zero_PA_amps_only=zero_PA_amps_only)
    result = amplitude(
        dict(
            chi1=0.3,
            chi2=-0.4,
            nu=0.2,
            p=np.array(UPSTREAM_AMPLITUDE_P),
            deltaM=np.array(UPSTREAM_AMPLITUDE_DELTAM),
            delta_chit1=np.array(UPSTREAM_AMPLITUDE_DELTA_CHIT1),
        ),
        specific_modes=UPSTREAM_AMPLITUDE_MODES,
        require_mass_distance_amplitude_scaling=False,
    )
    expected = -np.array(
        UPSTREAM_AMPLITUDE_ZERO_PA if zero_PA_amps_only else UPSTREAM_AMPLITUDE_FULL
    )
    np.testing.assert_allclose(
        _to_host(result.amplitudes), expected, rtol=1e-13, atol=1e-15
    )


def test_symmetric_mass_ratio_is_taken_from_the_masses(amplitude):
    p = np.array([8.0, 12.0])
    kwargs = dict(require_mass_distance_amplitude_scaling=False)
    from_nu = amplitude(dict(chi1=0.1, chi2=0.2, nu=0.16, p=p), **kwargs)
    from_masses = amplitude(dict(chi1=0.1, chi2=0.2, m1=8.0, m2=2.0, p=p), **kwargs)
    np.testing.assert_allclose(
        _to_host(from_masses.amplitudes), _to_host(from_nu.amplitudes), rtol=1e-14
    )


def test_symmetric_mass_ratio_inconsistent_with_the_masses_is_rejected(amplitude):
    p = np.array([8.0, 12.0])
    kwargs = dict(require_mass_distance_amplitude_scaling=False)
    parameters = dict(chi1=0.1, chi2=0.2, m1=8.0, m2=2.0, p=p)
    # nu = 0.16 for these masses: giving it as well is allowed
    consistent = amplitude(dict(parameters, nu=0.16), **kwargs)
    from_masses = amplitude(parameters, **kwargs)
    np.testing.assert_allclose(
        _to_host(consistent.amplitudes), _to_host(from_masses.amplitudes), rtol=1e-14
    )
    with pytest.raises(ValueError, match="inconsistent with"):
        amplitude(dict(parameters, nu=0.2), **kwargs)


def test_adiabatic_amplitudes_agree_with_the_kerr_amplitudes_in_the_schwarzschild_limit(
    amplitude,
):
    """The 0PA piece is the Teukolsky amplitude of a circular orbit in Schwarzschild, so it agrees
    (to the interpolation error of the two models) with the Kerr eccentric amplitudes at
    ``chi1 = 0``, ``e = 0``. This fixes the overall sign under the FEW v3 convention."""
    from few.amplitude.models import KerrEccentricInterpAmplitude

    p = np.linspace(7.0, 15.0, 9)
    modes = [
        (2, 2, 0, 0),
        (2, 1, 0, 0),
        (3, 3, 0, 0),
        (4, 4, 0, 0),
        (2, -2, 0, 0),
        (3, -1, 0, 0),
    ]
    kerr = KerrEccentricInterpAmplitude()(
        dict(chi1=0.0, p=p, e=np.zeros_like(p), x=1.0),
        specific_modes=modes,
        require_mass_distance_amplitude_scaling=False,
    )
    adiabatic = amplitude.get_amplitudes_single_piece(
        p, data_key="0PA", specific_modes=modes
    )
    np.testing.assert_allclose(
        _to_host(adiabatic), _to_host(kerr.amplitudes), rtol=1e-3
    )


def test_negative_m_amplitudes_follow_from_the_positive_m_ones(amplitude):
    parameters = dict(chi1=0.2, chi2=-0.3, nu=0.1, p=np.linspace(7.0, 25.0, 5))
    modes = [(2, 2, 0, 0), (2, -2, 0, 0), (3, 1, 0, 0), (3, -1, 0, 0), (2, 0, 0, 0)]
    amps = _to_host(
        amplitude(
            parameters,
            specific_modes=modes,
            require_mass_distance_amplitude_scaling=False,
        ).amplitudes
    )
    # A_{l,-m} = (-1)^l conj(A_{lm}), and the m = 0 modes vanish
    np.testing.assert_array_equal(amps[:, 1], np.conj(amps[:, 0]))
    np.testing.assert_array_equal(amps[:, 3], -np.conj(amps[:, 2]))
    assert np.all(amps[:, 4] == 0)
    assert np.all(amps[:, 0] != 0)


def test_amplitudes_outside_the_data_are_rejected(amplitude):
    parameters = dict(chi1=0.0, chi2=0.0, nu=0.1)
    kwargs = dict(require_mass_distance_amplitude_scaling=False)
    for p in (5.5, 31.0):
        with pytest.raises(ValueError):
            amplitude(dict(parameters, p=np.array([p])), **kwargs)
        with pytest.raises(ValueError, match="outside the amplitude data range"):
            amplitude.get_amplitudes_single_piece(np.array([p]), data_key="1PA")
    with pytest.raises(ValueError, match="not in accepted list"):
        amplitude.get_amplitudes_single_piece(np.array([10.0]), data_key="2PA")
    with pytest.raises(ValueError):
        amplitude(dict(parameters, nu=0.3, p=np.array([10.0])), **kwargs)


def test_amplitudes_at_or_inside_the_pole_of_the_1pa_piece_are_rejected(amplitude):
    """The 1PA piece diverges at ``p = 6``, so its range, and the domain of the model, start
    there, with ``p = 6`` itself excluded."""
    parameters = dict(chi1=0.0, chi2=0.0, nu=0.1)
    kwargs = dict(require_mass_distance_amplitude_scaling=False)
    assert amplitude.model_parameters.domain.p_min == 6.0
    for p in (5.99, 6.0):
        with pytest.raises(ValueError):
            amplitude.get_amplitudes_single_piece(np.array([10.0, p]), data_key="1PA")
        with pytest.raises(ValueError):
            amplitude(dict(parameters, p=np.array([p])), **kwargs)
    with pytest.raises(ValueError, match="diverges at p = 6.0"):
        amplitude.get_amplitudes_single_piece(np.array([6.0]), data_key="1PA")
    piece = amplitude.get_amplitudes_single_piece(np.array([6.01]), data_key="1PA")
    assert np.all(np.isfinite(_to_host(piece)))
    # the adiabatic piece has no pole
    piece = amplitude.get_amplitudes_single_piece(np.array([5.99]), data_key="0PA")
    assert np.all(np.isfinite(_to_host(piece)))


def test_amplitude_pickles(amplitude):
    from few.amplitude.models import Circular1PAT1RInterpAmplitude

    restored = pickle.loads(
        pickle.dumps(Circular1PAT1RInterpAmplitude(zero_PA_amps_only=True))
    )
    assert restored.zero_PA_amps_only is True


# -- waveform model ---------------------------------------------------------------------------


def test_waveform_runs(waveform):
    """Ported from FEW v2: the default waveform generates without error."""
    h = _polarisations(waveform, PARAMS, 0.1 * YRSID_SI)
    assert len(h) > 0
    assert np.all(np.isfinite(h))
    assert np.any(h != 0)


def test_fd_waveform_runs(waveform):
    """Ported from FEW v2: the waveform generates in the frequency domain."""
    h = _polarisations(waveform, PARAMS, 0.1 * YRSID_SI, output_domain="fd")
    assert len(h) > 0
    assert np.all(np.isfinite(h))
    assert np.any(h != 0)


@pytest.mark.parametrize("name", list(UPSTREAM_WAVEFORM))
def test_waveform_matches_few_v2(waveform, name):
    """The source-frame waveform is minus that of FEW v2 (the change of polarisation
    convention), to a part in 1e5 of its amplitude."""
    case = UPSTREAM_CASES[name]
    parameters = _trajectory_parameters(
        case, Phi_phi=0.3, distance=1.0, theta=0.7, phi=0.4
    )
    generator = waveform(
        parameters,
        output_domain="td",
        output_frame="source",
        # the tolerance the FEW v2 reference was generated with (its default)
        trajectory_kwargs=dict(duration=0.01 * YRSID_SI, abs_tol=1e-11),
        amplitude_kwargs=dict(override_angle_conventions=True),
    )
    h = _to_host(generator.get_polarisations(dt=DT, output_frame="source"))
    expected = -np.array(UPSTREAM_WAVEFORM[name])
    np.testing.assert_allclose(
        h[UPSTREAM_WAVEFORM_SAMPLES],
        expected,
        rtol=0.0,
        atol=1e-5 * np.abs(expected).max(),
    )


@pytest.mark.parametrize("m2, mm_min, mm_max", [(1e1, 0.0, 1e-8), (1e5, 1e-5, 1e-2)])
def test_no_evolve_primary_zero_PA_amps(waveform, m2, mm_min, mm_max):
    """Ported from FEW v2: turning off the evolution of the primary and the 1PA amplitude
    corrections gives a small (but nonzero) mismatch from the default, which grows with the mass
    ratio."""
    from few.waveform import GSFCircular1PAT1RWaveform

    waveform_off = GSFCircular1PAT1RWaveform(
        trajectory_model_kwargs=dict(evolve_primary=False),
        amplitude_model_kwargs=dict(zero_PA_amps_only=True),
    )
    # scale the primary spin with the mass ratio
    parameters = dict(PARAMS, m2=m2, chi1=m2 / PARAMS["m1"])
    h_default = _polarisations(waveform, parameters, 0.1 * YRSID_SI)
    h_off = _polarisations(waveform_off, parameters, 0.1 * YRSID_SI)

    n = min(len(h_default), len(h_off))
    mm = get_mismatch(h_default[:n], h_off[:n])
    assert mm_min < mm < mm_max


def test_no_evolve_primary(waveform):
    """Ported from FEW v2: turning off the evolution of the primary alone gives a small (but
    nonzero) mismatch from the default. The dephasing from the horizon fluxes builds up slowly, so
    use a long inspiral starting at large p."""
    from few.waveform import GSFCircular1PAT1RWaveform

    waveform_off = GSFCircular1PAT1RWaveform(
        trajectory_model_kwargs=dict(evolve_primary=False)
    )
    m2 = 1e4
    parameters = dict(PARAMS, m2=m2, chi1=m2 / PARAMS["m1"], p=20.0)
    h_default = _polarisations(waveform, parameters, 1.0 * YRSID_SI)
    h_off = _polarisations(waveform_off, parameters, 1.0 * YRSID_SI)

    n = min(len(h_default), len(h_off))
    mm = get_mismatch(h_default[:n], h_off[:n])
    assert 1e-10 < mm < 1e-6


def test_waveform_model_pickles(waveform):
    restored = pickle.loads(pickle.dumps(waveform))
    h = _polarisations(restored, PARAMS, 1e4)
    np.testing.assert_array_equal(h, _polarisations(waveform, PARAMS, 1e4))
