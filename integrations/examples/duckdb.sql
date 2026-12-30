-- The adult census data: who earns more than 50,000? Run from the directory that has adult.data and adult.test in raw/.
CREATE MACRO census(file, header_lines) AS TABLE
    SELECT row_number() OVER () AS id, (trim(rtrim(earns, '.')) = '>50K')::INT AS label, * EXCLUDE (earns)
    FROM read_csv(file, header = false, skip = header_lines, nullstr = '?', names = ['age', 'workclass', 'fnlwgt', 'education', 'education_num',
        'marital', 'occupation', 'relationship', 'race', 'sex', 'gain', 'loss', 'hours', 'country', 'earns']);
CREATE TABLE train AS FROM census('raw/adult.data', 0);
CREATE TABLE test AS FROM census('raw/adult.test', 1);

-- One model. Text columns are categories.
CREATE TABLE models AS
SELECT 'all' AS name, orge_train(label, {'age': age, 'workclass': workclass, 'education_num': education_num, 'marital': marital,
        'occupation': occupation, 'sex': sex, 'gain': gain, 'loss': loss, 'hours': hours},
    {'objective': 'binary:logistic', 'rounds': 100, 'max_depth': 5, 'eta': 0.1}) AS model
FROM train;

SELECT round(avg(((p > 0.5)::INT = label)::INT), 4) AS accuracy
FROM (SELECT label, orge_predict(model, test) AS p FROM test, models WHERE name = 'all');

-- One model for each sex, each used for its own rows.
CREATE TABLE by_sex AS
SELECT sex, orge_train(label, {'age': age, 'education_num': education_num, 'marital': marital, 'hours': hours}, {'objective': 'binary:logistic', 'rounds': 50}) AS model FROM train GROUP BY sex;

SELECT sex, count(*) AS people, round(avg(orge_predict(model, test)), 3) AS predicted, round(avg(label), 3) AS actual
FROM test JOIN by_sex USING (sex) GROUP BY sex ORDER BY sex;

-- What the model uses, and why it gives a row its prediction (the last value is the bias).
SELECT i.feature, round(i.gain, 1) AS gain FROM (SELECT unnest(orge_importance(model)) AS i FROM models) ORDER BY i.gain DESC LIMIT 3;
SELECT orge_predict_list(model, test, 'contribs')[1:3] AS first_three FROM test, models WHERE id = 1;
