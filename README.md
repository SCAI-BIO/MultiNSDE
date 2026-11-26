# MultiNSDEs

## Description

This repository contains the official implementation of **MultiNSDEs**. Full details of the approach can be found in the [paper](https://doi.org/10.1016/j.jbi.2026.105130) published in the *Journal of Biomedical Informatics*. 

--------

## Download

To download everything from this repository onto your local directory, execute the following line on your terminal:
```
$ git https://github.com/SCAI-BIO/MultiNSDE.git MultiNSDEs
$ cd MultiNSDEs
```

--------

## Setting the environment

First you need to set an environment. The model has been tested using the "SDGAD" environment. Please create it using

```
$ conda env create -f environment.yml
$ conda activate SDGAD
```

--------

## Data

The datasets used in the paper are not included in this repository and must be obtained independently from their respective data providers through the following portals or data request forms:

- [A4](https://www.a4studydata.org/)
- [PRO-ACT](https://ncri1.partners.org/ProACT/Document/DisplayLatest/9)
- [DATATOP](https://www.ninds.nih.gov/sites/default/files/migrate-documents/sig_form_revised_508c.pdf)

Access to these datasets is subject to the respective data providers' access requirements and data use agreements.

Once access has been obtained, please preprocess the selected dataset as described in the supplementary material of the paper. It is recommended to organize the preprocessed data into three separate sets:

1. **Prognosis model data**  
   Data used for training and evaluating the prognosis models.

2. **Causal ML model data**  
   This dataset is essentially the same as in (1), but restricted to patients with **non-missing baseline values**.

3. **Propensity score and observation model data**  
   Data used to train the models required for estimating treatment assignment and observation probabilities.

--------

## Organization

### MultiNSDEs

This folder contains the code to run MultiNSDEs for both prognosis and causal infrence. For a deeper look into the **MultiNSDE** implementation, navigate to the **Networks** folder.


#### MultiNSDEs/Prognosis

This folder contains code to run MultiNSDEs for **prognosis tasks**, including **prediction**, **reconstruction**, and **counterfactual simulations** allowing digital twins generation.  

#### MultiNSDEs/Causal

This folder contains code to run **MultiNSDEs** as outcome models for causal inference.


### MultiNODEs

The **MultiNODEs** folder contains an adapted version of the official [code](https://github.com/SCAI-BIO/MultiNODEs.git) modified to work with the datasets and scenarios described in the paper.


--------

## Run

### Bash scripts

We provide an example showing how to run our model for each dataset, both for the prognosis model and the causal inference approach. For details on the parameters used for each model, please refer to the `configx.sh` file inside each `bas_script/MultiNSDEs/dataset` folder.

To train the model, simply run the `train.sh` script, the model will be trained and validated automatically. If you want to run the model in **extrapolation mode**, just change the `extrapolation` parameter to 1 in the `config1.sh` file and run the `train1.sh` script again, or use directly the `train2.sh`.

--------
## Citation

If you use MultiNSDEs or any part of this repository in your research,
please cite the following [paper](https://doi.org/10.1016/j.jbi.2026.105130):

```bibtex
@article{valderrama2026multinsde,
  title   = {{MultiNSDE}: treatment-aware neural {SDEs} for generative modeling of real and counterfactual patient trajectories},
  author  = {Valderrama, Diego and Fourtoy, Achille and Mähler, India and Gerken, Annika and Stodtmann, Sven and Fröhlich, Holger},
  journal = {Journal of Biomedical Informatics},
  pages   = {105130},
  year    = {2026},
  doi     = {10.1016/j.jbi.2026.105130}
}
```

--------

## Contact
- [Prof. Dr. Holger Fröhlich](mailto:holger.froehlich@scai.fraunhofer.de)
- [Diego Valderrama](mailto:diego.felipe.valderrama.nino@scai.fraunhofer.de)
- Department of Biomedical AI & Data Science, Fraunhofer Institute for Algorithms and Scientific Computing (SCAI), Schloss Birlinghoven, 1, 53757 Sankt Augustin.
