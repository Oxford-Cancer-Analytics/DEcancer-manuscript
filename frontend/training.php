<?php
$pageTitle = 'Training';
$activePage = 'training';
require __DIR__ . '/includes/auth.php';
requireRole('researcher', 'admin');

$classifiers = [
    ['Random Forest', 1.0000, true],
    ['Support Vector Machine', 0.998291, false],
    ['Logistic Regression', 0.907692, false],
    ['Multi-layer Perceptron', 0.804274, false],
];
$augmentation = [
    ['No augmentation', 'Original data', 0.9906, 0.9735, 1.0000, true],
    ['Balanced (5_1_1)', '1 : 1', 0.9722, 0.9272, 0.9953, false],
    ['Early-labeled (5_1_4)', '1 : 4', 0.9766, 0.9621, 0.9929, false],
    ['Cancer-free (5_4_1)', '4 : 1', 0.9605, 0.8590, 0.9874, false],
];
$parameterResults = [
    ['Tree depth (max_depth)', [['None', 0.9829, true], ['20', 0.9829, false], ['10', 0.9828, false], ['5', 0.9792, false]]],
    ['Features per split (max_features)', [['sqrt', 0.9898, true], ['0.5', 0.9838, false], ['1.0', 0.9723, false]]],
    ['Minimum samples per leaf (min_samples_leaf)', [['1', 0.9833, true], ['2', 0.9819, false], ['4', 0.9807, false]]],
    ['Class weighting (class_weight)', [['balanced', 0.9839, true], ['None', 0.9800, false]]],
];
include __DIR__ . '/includes/header.php';
?>
      <section class="card training-intro">
        <div>
          <span class="badge">MODEL DEVELOPMENT</span>
          <h2>How the model choices were made</h2>
          <p>From choosing a classifier to deciding which inputs to use, explore the comparisons behind the cancer versus cancer-free model.</p>
        </div>
        <div class="training-intro-aside">
          <strong>4 stages</strong>
          <span>One path from candidate models to a research tool</span>
        </div>
      </section>

      <nav class="training-steps" aria-label="Model selection stages">
        <a href="#classifier"><span>01</span> Classifier</a>
        <a href="#parameters"><span>02</span> Parameters</a>
        <a href="#augmentation"><span>03</span> Augmentation</a>
        <a href="#features"><span>04</span> Features</a>
      </nav>

      <section class="card training-section" id="classifier">
        <div class="training-heading">
          <div>
            <span class="model-kicker">01 / CLASSIFIER COMPARISON</span>
            <h2>Which model separates the classes?</h2>
            <p>Four classifiers were compared using the area under the ROC curve (AUC). A higher AUC means better separation of cancer and cancer-free samples across decision thresholds.</p>
          </div>
          <span class="training-decision">Selected: Random Forest</span>
        </div>

        <div class="training-methods">
          <article class="training-method">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <path class="art-axis" d="M12 8v56h136"/>
              <path class="art-line" d="M20 59C54 58 61 19 96 18h42"/>
              <circle class="art-dot" cx="30" cy="55" r="3"/><circle class="art-dot" cx="51" cy="51" r="3"/><circle class="art-dot" cx="85" cy="22" r="3"/><circle class="art-dot" cx="124" cy="18" r="3"/>
            </svg>
            <h3>Logistic Regression</h3>
            <p>A linear model that assigns a coefficient to each input. Its coefficients make the model relatively easy to interpret.</p>
          </article>
          <article class="training-method">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <path class="art-link" d="M27 21 80 13 133 21M27 21 80 38 133 21M27 21 80 63 133 55M27 55 80 13 133 55M27 55 80 38 133 55M27 55 80 63 133 21"/>
              <circle class="art-dot" cx="27" cy="21" r="6"/><circle class="art-dot" cx="27" cy="55" r="6"/><circle class="art-dot" cx="80" cy="13" r="6"/><circle class="art-dot" cx="80" cy="38" r="6"/><circle class="art-dot" cx="80" cy="63" r="6"/><circle class="art-dot" cx="133" cy="21" r="6"/><circle class="art-dot" cx="133" cy="55" r="6"/>
            </svg>
            <h3>Multi-layer Perceptron</h3>
            <p>A neural network that can learn complex relationships and interactions between inputs.</p>
          </article>
          <article class="training-method training-method-selected">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <path class="art-line" d="M80 10v12M80 22 42 39M80 22l38 17M42 39 22 60M42 39l19 21M118 39 99 60M118 39l20 21"/>
              <circle class="art-dot" cx="80" cy="10" r="6"/><circle class="art-dot" cx="42" cy="39" r="6"/><circle class="art-dot" cx="118" cy="39" r="6"/><circle class="art-dot" cx="22" cy="60" r="5"/><circle class="art-dot" cx="61" cy="60" r="5"/><circle class="art-dot" cx="99" cy="60" r="5"/><circle class="art-dot" cx="138" cy="60" r="5"/>
            </svg>
            <h3>Random Forest</h3>
            <p>Combines predictions from many decision trees. Different trees examine different samples and features.</p>
          </article>
          <article class="training-method">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <path class="art-link art-dash" d="M53 8 15 68M91 8 53 68"/>
              <path class="art-line" d="M72 8 34 68"/>
              <circle class="art-dot" cx="25" cy="18" r="5"/><circle class="art-dot" cx="35" cy="35" r="5"/><circle class="art-dot" cx="16" cy="45" r="5"/>
              <circle class="art-dot-alt" cx="104" cy="22" r="5"/><circle class="art-dot-alt" cx="92" cy="48" r="5"/><circle class="art-dot-alt" cx="128" cy="42" r="5"/>
            </svg>
            <h3>Support Vector Machine</h3>
            <p>Finds a boundary that separates classes with a wide margin; kernels can model non-linear boundaries.</p>
          </article>
        </div>

        <figure class="training-chart">
          <div class="training-chart-heading">
            <div><h3>Reported classifier comparison</h3><p>AUC on a 0 to 1 scale</p></div>
            <span class="badge">HIGHER IS BETTER</span>
          </div>
          <div class="training-bars">
            <?php foreach ($classifiers as [$name, $auc, $selected]): ?>
              <div class="training-bar-row">
                <span><?= htmlspecialchars($name) ?></span>
                <div class="training-bar-track" aria-hidden="true"><div class="training-bar-fill<?= $selected ? ' selected' : '' ?>" style="width: <?= $auc * 100 ?>%"></div></div>
                <strong><?= number_format($auc, 6) ?></strong>
              </div>
            <?php endforeach; ?>
          </div>
          <figcaption>The selection notes report the highest AUC for Random Forest. AUC alone does not describe errors at a particular threshold or guarantee performance on new data.</figcaption>
        </figure>
      </section>

      <section class="card training-section" id="parameters">
        <div class="training-heading">
          <div>
            <span class="model-kicker">02 / HYPERPARAMETER TUNING</span>
            <h2>How should the forest be configured?</h2>
            <p>Mean AUC for each parameter value across the reported configurations, on a 0 to 1 scale. Highlighted bars mark the current test settings.</p>
          </div>
          <span class="training-decision">648 reported results</span>
        </div>
        <?php foreach ($parameterResults as [$parameter, $values]): ?>
          <div class="training-chart">
            <div class="training-chart-heading"><h3><?= htmlspecialchars($parameter) ?></h3></div>
            <div class="training-bars">
              <?php foreach ($values as [$value, $auc, $selected]): ?>
                <div class="training-bar-row">
                  <span><?= htmlspecialchars($value) ?><?= $selected ? ' (current)' : '' ?></span>
                  <div class="training-bar-track" aria-hidden="true"><div class="training-bar-fill<?= $selected ? ' selected' : '' ?>" style="width: <?= $auc * 100 ?>%"></div></div>
                  <strong><?= number_format($auc, 4) ?></strong>
                </div>
              <?php endforeach; ?>
            </div>
          </div>
        <?php endforeach; ?>
      </section>

      <section class="card training-section" id="augmentation">
        <div class="training-heading">
          <div>
            <span class="model-kicker">03 / DATA AUGMENTATION</span>
            <h2>Should we add synthetic samples?</h2>
            <p>When groups are underrepresented, a model may learn less about them. Kernel density estimation (KDE) can generate synthetic training samples to change the balance between groups.</p>
          </div>
          <span class="training-decision">Current test: no KDE</span>
        </div>
        <figure class="training-chart">
          <div class="training-chart-heading">
            <div><h3>Average AUC by augmentation method</h3><p>Across eight cancer types and the pan-cancer model</p></div>
            <span class="badge">0 TO 1 SCALE</span>
          </div>
          <div class="training-bars">
            <?php foreach ($augmentation as [$name, $ratio, $mean, $min, $max, $selected]): ?>
              <div class="training-bar-row">
                <span><?= htmlspecialchars($name) ?></span>
                <div class="training-bar-track" aria-hidden="true"><div class="training-bar-fill<?= $selected ? ' selected' : '' ?>" style="width: <?= $mean * 100 ?>%"></div></div>
                <strong><?= number_format($mean, 4) ?></strong>
              </div>
            <?php endforeach; ?>
          </div>
          <figcaption>No augmentation had the highest average in this comparison. This result alone does not establish that the dataset is balanced or that augmentation cannot help other datasets.</figcaption>
        </figure>
        <div class="table-wrap training-table">
          <table>
            <caption>Augmentation methods and AUC range</caption>
            <thead><tr><th scope="col">Method</th><th scope="col">Synthetic samples: cancer-free : cancer</th><th scope="col">Mean AUC</th><th scope="col">Min AUC</th><th scope="col">Max AUC</th></tr></thead>
            <tbody>
              <?php foreach ($augmentation as [$name, $ratio, $mean, $min, $max, $selected]): ?>
                <tr<?= $selected ? ' class="training-selected-row"' : '' ?>><th scope="row"><?= htmlspecialchars($name) ?></th><td><?= htmlspecialchars($ratio) ?></td><td><?= number_format($mean, 4) ?></td><td><?= number_format($min, 4) ?></td><td><?= number_format($max, 4) ?></td></tr>
              <?php endforeach; ?>
            </tbody>
          </table>
        </div>
        <p class="training-small">For these cancer-versus-cancer-free runs, the first number in each KDE method name is an augmentation factor of 5; the remaining numbers describe the synthetic cancer-free-to-cancer ratio. Despite the early-stage label in the selection notes, this binary setup does not separately sample early- and late-stage cancer. The original-data row uses no synthetic samples. Minima and maxima show variation across the reported cancer models.</p>
      </section>

      <section class="card training-section" id="features">
        <div class="training-heading">
          <div>
            <span class="model-kicker">04 / FEATURE SELECTION</span>
            <h2>Which inputs should the model use?</h2>
            <p>Feature selection narrows the inputs before training. Different methods look for useful signals in different ways; they are not measures of a feature's contribution to an individual prediction.</p>
          </div>
          <span class="training-decision">Selection decision: all features</span>
        </div>
        <div class="training-methods" aria-label="Available feature selection methods">
          <article class="training-method">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <path class="art-axis" d="M20 10v55h120"/>
              <path class="art-line" d="M43 57V38M68 57V24M93 57V44M118 57V17"/>
              <circle class="art-dot" cx="43" cy="38" r="4"/><circle class="art-dot" cx="68" cy="24" r="4"/><circle class="art-dot" cx="93" cy="44" r="4"/><circle class="art-dot" cx="118" cy="17" r="4"/>
            </svg>
            <h3>Univariate (ANOVA)</h3>
            <p>Tests each feature separately for differences between classes. It does not consider interactions between features.</p>
          </article>
          <article class="training-method training-method-selected">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <path class="art-link" d="M53 22 78 39 104 22M53 22 52 54 78 39 104 54 104 22"/>
              <circle class="art-dot" cx="53" cy="22" r="5"/><circle class="art-dot" cx="52" cy="54" r="5"/><circle class="art-dot-alt" cx="78" cy="39" r="6"/><circle class="art-dot" cx="104" cy="22" r="5"/><circle class="art-dot" cx="104" cy="54" r="5"/>
            </svg>
            <h3>MultiSURF</h3>
            <p>Ranks features by how well they distinguish nearby samples from different classes. It can account for feature interactions and is used in the comparison below.</p>
          </article>
          <article class="training-method">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <path class="art-axis" d="M15 62h130"/>
              <path class="art-line" d="M20 61C43 60 43 23 67 22s26 38 49 39"/>
              <path class="art-link" d="M43 59C63 58 74 36 93 35s23 23 43 24"/>
              <circle class="art-dot" cx="54" cy="59" r="3"/><circle class="art-dot" cx="72" cy="59" r="3"/><circle class="art-dot-alt" cx="101" cy="59" r="3"/>
            </svg>
            <h3>KDE-MultiSURF</h3>
            <p>Applies MultiSURF to KDE-augmented training data. Selection depends on the augmented samples.</p>
          </article>
          <article class="training-method">
            <svg class="training-method-art" viewBox="0 0 160 76" aria-hidden="true">
              <circle class="art-line" cx="65" cy="38" r="24"/><circle class="art-line" cx="95" cy="38" r="24"/>
              <circle class="art-dot" cx="80" cy="30" r="4"/><circle class="art-dot" cx="80" cy="46" r="4"/>
            </svg>
            <h3>Intersected</h3>
            <p>Keeps features selected by both univariate and MultiSURF methods. It requires agreement between the two methods.</p>
          </article>
        </div>
        <?php
        $featureResults = [
            ['Breast', 18, 0.9964, 0.9920],
            ['Colorectum', 39, 0.9959, 0.9967],
            ['Esophagus', 21, 0.9750, 0.9792],
            ['Liver', 23, 1.0000, 0.9993],
            ['Lung', 21, 0.9964, 0.9997],
            ['Ovary', 8, 0.9991, 0.9914],
            ['Pan-cancer', 32, 0.9956, 0.9952],
            ['Pancreas', 39, 0.9931, 0.9911],
            ['Stomach', 24, 0.9770, 0.9722],
        ];
        ?>
        <figure class="training-chart">
          <div class="training-chart-heading">
            <div><h3>Change in AUC</h3><p>After MultiSURF minus before; scale: -0.0100 to +0.0100</p></div>
            <span class="badge">43 INPUTS BEFORE SELECTION</span>
          </div>
          <div class="training-bars">
            <?php foreach ($featureResults as [$name, $count, $allAuc, $selectedAuc]): ?>
              <?php $aucChange = $selectedAuc - $allAuc; $barWidth = abs($aucChange) / 0.01 * 50; ?>
              <div class="training-bar-row">
                <span><?= htmlspecialchars($name) ?><strong><?= sprintf(' (%d)', $count) ?></strong></span>
                <div class="training-delta-track" aria-hidden="true"><div class="training-delta-fill<?= $aucChange > 0 ? ' positive' : '' ?>" style="left: <?= $aucChange < 0 ? 50 - $barWidth : 50 ?>%; width: <?= $barWidth ?>%"></div></div>
                <strong><?= sprintf('%+.4f', $aucChange) ?></strong>
              </div>
            <?php endforeach; ?>
          </div>
          <figcaption>Negative values mean lower AUC after selection; positive values mean higher AUC. Changes are calculated from the displayed four-decimal scores.</figcaption>
        </figure>

      <section class="card training-outro">
        <div><h2>See how the model performed</h2><p>Explore held-out test results, including ROC curves and confusion matrices for each cancer type.</p></div>
        <a class="button" href="model.php">View model performance</a>
      </section>

<?php include __DIR__ . '/includes/footer.php'; ?>
