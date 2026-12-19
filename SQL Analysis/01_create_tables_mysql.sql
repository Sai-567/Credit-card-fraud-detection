CREATE DATABASE fraud_analytics;
USE fraud_analytics;

CREATE TABLE customers (
    Customer_ID        VARCHAR(10)  NOT NULL,
    Age                INT          NOT NULL,
    Gender             VARCHAR(10)  NOT NULL,
    City               VARCHAR(30)  NOT NULL,
    Card_Type          VARCHAR(15)  NOT NULL,
    Credit_Limit_INR   INT          NOT NULL,
    Account_Open_Date  DATE         NOT NULL,
    PRIMARY KEY (Customer_ID)
);

CREATE TABLE transactions (
    Transaction_ID         VARCHAR(12)   NOT NULL,
    Customer_ID            VARCHAR(10)   NOT NULL,
    Transaction_DateTime   DATETIME      NOT NULL,
    Transaction_Hour       TINYINT       NOT NULL,
    Amount_INR             DECIMAL(12,2) NOT NULL,
    Merchant_Category      VARCHAR(30)   NOT NULL,
    Transaction_Channel    VARCHAR(15)   NOT NULL,
    Device_Type            VARCHAR(15)   NOT NULL,
    Card_Present           TINYINT       NOT NULL,
    Transaction_City       VARCHAR(30)   NOT NULL,
    Is_International       TINYINT       NOT NULL,
    Distance_From_Home_KM  DECIMAL(8,1)  NOT NULL,
    Transactions_Last_24H  INT           NOT NULL,
    Is_Fraud               TINYINT       NOT NULL,
    PRIMARY KEY (Transaction_ID),
    FOREIGN KEY (Customer_ID) REFERENCES customers (Customer_ID)
);

SELECT COUNT(*) AS customer_rows FROM customers;
SELECT COUNT(*) AS transaction_rows FROM transactions;
SELECT SUM(Is_Fraud) AS fraud_rows, ROUND(AVG(Is_Fraud)*100, 2) AS fraud_percent FROM transactions;
SELECT Merchant_Category, COUNT(*) AS txns, SUM(Is_Fraud) AS fraud
FROM transactions GROUP BY Merchant_Category ORDER BY fraud DESC;
