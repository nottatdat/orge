-- The adult census data: who earns more than 50,000? adult.data and adult.test lie in user_files.
CREATE TABLE census (age Int32, workclass String, fnlwgt Int32, education String, education_num Int32, marital String, occupation String, relationship String,
    race String, sex String, gain Int32, loss Int32, hours Int32, country String, earns String, part String, id UInt64) ENGINE = MergeTree ORDER BY (part, id);
INSERT INTO census SELECT *, 'train', rowNumberInAllBlocks() FROM file('adult.data', 'CSV', 'age Int32, workclass String, fnlwgt Int32, education String, education_num Int32, marital String, occupation String, relationship String, race String, sex String, gain Int32, loss Int32, hours Int32, country String, earns String') SETTINGS input_format_allow_errors_num = 5;
INSERT INTO census SELECT *, 'test', rowNumberInAllBlocks() FROM file('adult.test', 'CSV', 'age Int32, workclass String, fnlwgt Int32, education String, education_num Int32, marital String, occupation String, relationship String, race String, sex String, gain Int32, loss Int32, hours Int32, country String, earns String') SETTINGS input_format_allow_errors_num = 5;

-- One model, as a file in the directory of the models. All columns except those with a role are features; String columns are categories.
INSERT INTO FUNCTION file('orge_models/census.ubj', 'RawBLOB', 'model String') SELECT model FROM executable(
    'orge-clickhouse train label=label order=id objective=binary:logistic rounds=100 max_depth=5 eta=0.1', 'Native', 'model String',
    (SELECT id, earns LIKE '%>50K%' AS label, age, workclass, education_num, marital, sex, hours FROM census WHERE part = 'train'))
SETTINGS engine_file_truncate_on_insert = 1;

SELECT round(avg((p > 0.5) = label), 4) AS accuracy FROM (
    SELECT earns LIKE '%>50K%' AS label, orge_predict_map('census',
        map('age', toString(age), 'workclass', workclass, 'education_num', toString(education_num), 'marital', marital, 'sex', sex, 'hours', toString(hours))) AS p
    FROM census WHERE part = 'test');

-- One model for each sex, each in a file of its own: sex_Male.ubj and sex_Female.ubj.
INSERT INTO FUNCTION file('orge_models/{_partition_id}.ubj', 'Template', 'sex String, model String') PARTITION BY 'sex_' || sex
SELECT * FROM executable('orge-clickhouse train by=sex label=label order=id objective=binary:logistic rounds=50', 'Native', 'sex String, model String',
    (SELECT id, trimLeft(sex) AS sex, earns LIKE '%>50K%' AS label, age, education_num, hours FROM census WHERE part = 'train'))
SETTINGS engine_file_truncate_on_insert = 1, format_template_row_format = '${model:Raw}', format_template_resultset_format = '${data}', format_template_rows_between_delimiter = '';

SELECT trimLeft(sex) AS s, count() AS people, round(avg(orge_predict('sex_' || trimLeft(sex), [age, education_num, hours])), 3) AS predicted
FROM census WHERE part = 'test' GROUP BY s ORDER BY s;
