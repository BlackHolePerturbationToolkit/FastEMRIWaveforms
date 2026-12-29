# Contributors

Below is a list of those who have contributed code or data to the releases of FEW. Note this is not an exhaustive list of those who have contributed to FEW development for each version, as often people are also involved via extensive discussion and paper writing.

- FEW v3.0 (Refactoring)
	* [Yaxin Cui](https://github.com/YaxinCui) </br>
		Development of the Apple Silicon Metal backend for the interpolated time-domain mode summation.
	* [Abhishek Tiwari](https://github.com/Abhi210) </br>
		Port of AAK code during refactor.
	* Rohan Raha </br>
		Tutorials / documentation
	* [Junhao Chen](https://github.com/yisuanwang) </br>
		Fix unbounded pre-init logger buffering, integrator buffer retention on failed trajectories, and standalone PN5 compiled step-loop initialization.

- FEW v2.2 (Circular 1PA model added)
	* [Sarp Akcay](https://github.com/akcays2)</br>
		External reviewer of circular 1PA model.
	* [Christian Chapman-Bird](https://github.com/cchapmanbird)</br>
		Internal reviewer of model, updates to build structure
	* [Bert Depoorter](https://github.com/BertDepoorter) </br>
		Internal reviewer of model, small fixes to GPU version of model.
    * [Loic Honet](https://github.com/honetloic)  </br>
		Initial development of the Circ1PAT1R trajectory, amplitude, waveform modules. Development of the Circ1PAT1R trajectory module. Importing in FEW 1PAT1R datasets from WaSABI. Internal and external developer of Circ1PAT1R.
	* [Benjamin Leather](https://github.com/bleather)  </br>
		Chair of the external review of circular 1PA model.
	* [Philip Lynch](https://github.com/Philip-Lynch)  </br>
		Initial development of the Circ1PAT1R waveform module. Development of the Circ1PAT1R waveform and trajectory modules. Internal and external developer of Circ1PAT1R.
	* [Josh Mathews](https://github.com/joshbmat)  </br>
		Development of the Circ1PAT1R amplitude and waveform modules. Internal and external developer of Circ1PAT1R.
	* [Zachary Nasipak](https://github.com/znasipak)  </br>
		Internal reviewer of model, updated documentation, patched bugs identified in review. Chair of the internal review.
	* [Adam Pound](https://github.com/adamrpound)  </br>
		Contributed to formulation and implementation of Circ1PAT1R. Scripts for 2SF data generation. Validation of data quality. Internal and external reviewee of Circ1PAT1R.
	* [Jonathan Thompson](https://github.com/thompsonphys)</br>
		Internal reviewer of model.
	* [David Trestini](https://github.com/davidtrestini)</br>
		External reviewer of circular 1PA model.
	* [Barry Wardell](https://github.com/barrywardell)</br>
		Prepared underlying datasets, contributed to implementation of whole model.
	* [Chris Whittall](https://github.com/cwhittall)</br>
		Initial implementation of AmplitudeCirc1PAT1R, initial error handling and warning infrastructure, documentation.


- FEW v2.1 (Kerr eccentric equatorial review update)
    * [Christian Chapman-Bird](https://github.com/cchapmanbird) </br>
		Patched bugs and updated documentation based on review recommendations
    * [Bert Depoorter](https://github.com/BertDepoorter) </br>
		External reviewer of Kerr eccentric equatorial model
    * [Aldo Gamboa](https://github.com/aldogamboa) </br>
		External reviewer of Kerr eccentric equatorial model
    * [Robrecht Keijzer](https://github.com/RobrechtKeijzer) </br>
		External reviewer of Kerr eccentric equatorial model
    * [Benjamin Leather](https://github.com/bleather) </br>
		External reviewer of Kerr eccentric equatorial model
    * [Philip Lynch](https://github.com/Philip-Lynch)  </br>
		Patched bugs and updated documentation based on review recommendations
    * [Zachary Nasipak](https://github.com/znasipak)  </br>
		Patched bugs and updated documentation based on review recommendations
    * [Jonathan Thompson](https://github.com/thompsonphys) </br>
		External reviewer of Kerr eccentric equatorial model
    * [Barry Wardell](https://github.com/barrywardell) </br>
		External reviewer of Kerr eccentric equatorial model

- FEW v2.0 (Kerr eccentric equatorial waveforms added)
	* [Ollie Burke](https://github.com/OllieBurke)
	* [Christian Chapman-Bird](https://github.com/cchapmanbird) </br>
	  	Development and testing of trajectory and amplitude modules, refactoring of package structure, upgrading of existing framework for Kerr and elliptic, utility and mapping functions with numba.
	* [Michael Katz](https://github.com/mikekatz04)
	* [Shubham Kejriwal](https://github.com/perturber)
 	* [Philip Lynch](https://github.com/Philip-Lynch)  </br>
  		Testing and debugging of trajectory module and utility functions.
	* [Lorenzo Speri](https://github.com/lorenzsp)  </br>
	  	Initial development of trajectory.
	* [Zachary Nasipak](https://github.com/znasipak)  </br>
 		Generation of flux/amplitude data, transition to symmetric mass ratio convention, refactoring of mode handling and mode selection
	* [Maxime Pigou](https://github.com/mpigou) </br>
	   Refactoring of build procedure; automation in CI of tests execution, wheels deployment to PyPI and documentation build (github page/readthedocs); development of config and file management utilities
   	* Scott Hughes </br>
    		Generation of flux/amplitude data for cross-validation and investigations of data-grid structure.
	* Maurice Meus

- FEW [v1.5.1](https://github.com/znasipak/FastEMRIWaveforms-Soton-Hackathon-2025/tree/v1.5.1) (Frequency domain waveform added)
	* [Christian Chapman-Bird](https://github.com/cchapmanbird) </br>
		Kernel efficiency improvements and bug fixes
	* [Michael Katz](https://github.com/mikekatz04)
	* [Philip Lynch](https://github.com/Philip-Lynch)  </br>
  		Added limiting cases of frequencies and separatrix functions
	* Monica Rizzo
	* [Lorenzo Speri](https://github.com/lorenzsp) </br>
	  	Developer of the frequency domain model, testing of its efficiency and accuracy against the time domain model.
   	* Scott Hughes </br>
    		Writing of second-order SPA mathematical framework for frequency-domain waveform generation.

- FEW [v1.4.4](https://github.com/znasipak/FastEMRIWaveforms-Soton-Hackathon-2025/tree/v1.4.4)
	* [Christian Chapman-Bird](https://github.com/cchapmanbird) </br>
		Numerical root-finding for get_at_t functions
	* Ryuichi Fujita
	* Soichiro Isoyama
	* [Michael Katz](https://github.com/mikekatz04)
	* [Lorenzo Speri](https://github.com/lorenzsp)

- FEW [v1.0.0](https://github.com/znasipak/FastEMRIWaveforms-Soton-Hackathon-2025/tree/v1.0.0) (Initial release)
	* Alvin Chu
	* [Michael Katz](https://github.com/mikekatz04)
	* Scott Hughes </br>
		Generation of Schwarzschild, eccentric flux and amplitude data
	* [Niels Warburton](https://github.com/nielsw2) </br>
		Trajectory implementation
